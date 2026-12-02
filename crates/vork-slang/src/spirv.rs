/// Outlining bounds Slang's optimization graph; the device compiler still needs
/// freedom to inline large closure returns rather than spill them at each hit.
/// SPIR-V Function Control's DontInline bit is a performance hint, not semantics.
pub fn allow_driver_inlining(code: &mut [u8]) -> anyhow::Result<()> {
    let mut controls = Vec::new();
    for instruction in instructions(code)? {
        let instruction = instruction?;
        if instruction.opcode == ::spirv::Op::Function as u32 {
            anyhow::ensure!(instruction.bytes.len() == 20, "malformed SPIR-V function from Slang");
            let flags = instruction.word(3);
            if flags & 0x2 != 0 {
                controls.push((instruction.offset + 12, flags & !0x2));
            }
        }
    }
    for (offset, flags) in controls {
        code[offset..offset + 4].copy_from_slice(&flags.to_le_bytes());
    }
    Ok(())
}

fn word(bytes: &[u8]) -> u32 {
    u32::from_le_bytes(bytes.try_into().unwrap())
}

pub(crate) struct Instruction<'a> {
    pub offset: usize,
    pub opcode: u32,
    pub bytes: &'a [u8],
}

impl Instruction<'_> {
    pub fn word(&self, index: usize) -> u32 {
        word(&self.bytes[index * 4..][..4])
    }
}

/// Check module and instruction framing. Each consumer checks the operands
/// it interprets. Finish the cursor before publishing any rewritten module.
pub(crate) fn instructions(
    code: &[u8],
) -> anyhow::Result<impl Iterator<Item = anyhow::Result<Instruction<'_>>>> {
    anyhow::ensure!(
        code.len() >= 20 && word(&code[..4]) == 0x07230203,
        "invalid SPIR-V header"
    );
    let mut offset = 20;
    Ok(std::iter::from_fn(move || {
        if offset == code.len() {
            return None;
        }
        let start = offset;
        let bytes = &code[start..];
        let instruction = (|| {
            anyhow::ensure!(bytes.len() >= 4, "truncated SPIR-V instruction at byte {start}");
            let header = word(&bytes[..4]);
            let len = (header >> 16) as usize * 4;
            anyhow::ensure!(
                len >= 4 && len <= bytes.len(),
                "invalid SPIR-V instruction length at byte {start}"
            );
            Ok(Instruction {
                offset: start,
                opcode: header & 0xffff,
                bytes: &bytes[..len],
            })
        })();
        offset = instruction.as_ref().map_or(code.len(), |i| start + i.bytes.len());
        Some(instruction)
    }))
}

/// The expensive Barbershop callables had over 60,000 control-flow blocks
/// apiece before compaction. Large debug or constant sections do not create
/// the control-flow work that pays for running the optimizer a second time.
pub(crate) fn callable_needs_compaction(code: &[u8]) -> anyhow::Result<bool> {
    const COMPACT_BLOCKS: usize = 32_768;
    let mut blocks = 0;
    for instruction in instructions(code)? {
        let instruction = instruction?;
        if instruction.opcode == ::spirv::Op::Label as u32 {
            anyhow::ensure!(
                instruction.bytes.len() == 8,
                "malformed SPIR-V label at byte {}",
                instruction.offset
            );
            blocks += 1;
        }
    }
    Ok(blocks >= COMPACT_BLOCKS)
}

/// AMD's Vulkan compiler returns a raygen's largest callable payload in registers at
/// every call and allows the shader 120 vector registers. With a 102-word payload it
/// ran out of registers for spilled scalars and crashed. Every engine stage compiles
/// with the 68-word surface request, so no callable payload may be larger.
pub const MAX_CALLABLE_PAYLOAD_WORDS: u32 = 68;

#[derive(Debug)]
pub struct OversizedCallablePayload {
    variable: u32,
    pub words: u32,
}
impl std::fmt::Display for OversizedCallablePayload {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "callable payload %{} is {} words; the limit is {MAX_CALLABLE_PAYLOAD_WORDS}",
            self.variable, self.words)
    }
}
impl std::error::Error for OversizedCallablePayload {}

#[derive(Debug)]
pub struct RepeatedCallableLoop(String);
impl std::fmt::Display for RepeatedCallableLoop {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { f.write_str(&self.0) }
}
impl std::error::Error for RepeatedCallableLoop {}

/// Validate the final driver input, including modules loaded from cache.
pub fn check_shader_shape(code: &[u8]) -> anyhow::Result<()> {
    use ::spirv::{Op, StorageClass};
    use std::collections::{HashMap, HashSet};

    let mut graph = callable_loops::Graph::default();
    let mut payload_pointers = HashSet::new();
    let mut literal_indices = HashSet::new();
    let mut oversized = None;
    let mut sizes: HashMap<u32, u32> = HashMap::new();
    let mut constants = HashMap::new();
    let mut pointees = HashMap::new();
    for instruction in instructions(code)? {
        let instruction = instruction?;
        let Instruction { offset, opcode, bytes } = instruction;
        let len = bytes.len();
        let operand = |n| instruction.word(n);
        let size = |id: u32| sizes.get(&id).copied();
        let op = Op::from_u32(opcode);
        graph.instruction(op, bytes, offset)?;
        let entry = match op {
            Some(Op::TypeBool) if len == 8 => Some(1),
            Some(Op::TypeInt | Op::TypeFloat) if len >= 12 => Some(operand(2).div_ceil(32)),
            Some(Op::TypeVector | Op::TypeMatrix) if len == 16 => size(operand(2)).and_then(|n| n.checked_mul(operand(3))),
            Some(Op::TypeArray) if len == 16 => size(operand(2)).and_then(|n| n.checked_mul(*constants.get(&operand(3))?)),
            Some(Op::TypeStruct) if len >= 8 => bytes[8..len].chunks_exact(4).try_fold(0u32, |n, id| n.checked_add(size(word(id))?)),
            Some(Op::Constant | Op::ConstantNull) if len >= 12 => {
                literal_indices.insert(operand(2));
                if op == Some(Op::Constant) && len == 16 { constants.insert(operand(2), operand(3)); }
                None
            }
            Some(Op::TypePointer | Op::TypeUntypedPointerKHR) if len >= 12 => {
                if matches!(StorageClass::from_u32(operand(2)), Some(StorageClass::CallableDataKHR
                    | StorageClass::IncomingCallableDataKHR | StorageClass::RayPayloadKHR
                    | StorageClass::IncomingRayPayloadKHR | StorageClass::HitAttributeKHR)) {
                    payload_pointers.insert(operand(1));
                }
                if op == Some(Op::TypePointer) && len == 16 { pointees.insert(operand(1), operand(3)); }
                None
            }
            Some(Op::AccessChain | Op::InBoundsAccessChain | Op::PtrAccessChain | Op::InBoundsPtrAccessChain
                | Op::UntypedAccessChainKHR | Op::UntypedInBoundsAccessChainKHR
                | Op::UntypedPtrAccessChainKHR | Op::UntypedInBoundsPtrAccessChainKHR)
                if len >= 16 && payload_pointers.contains(&operand(1)) => {
                let first = if matches!(op, Some(Op::UntypedAccessChainKHR | Op::UntypedInBoundsAccessChainKHR
                    | Op::UntypedPtrAccessChainKHR | Op::UntypedInBoundsPtrAccessChainKHR)) { 20 } else { 16 };
                anyhow::ensure!(len >= first, "truncated payload access at byte {offset}");
                for index in bytes[first..len].chunks_exact(4).map(word) {
                    anyhow::ensure!(literal_indices.contains(&index),
                        "dynamic payload access %{} uses index %{index} at byte {offset}", operand(2));
                }
                None
            }
            Some(Op::Variable | Op::UntypedVariableKHR) if len >= 16 && matches!(StorageClass::from_u32(operand(3)),
                Some(StorageClass::CallableDataKHR | StorageClass::IncomingCallableDataKHR)) => {
                let words = if op == Some(Op::UntypedVariableKHR) {
                    (len >= 20).then(|| operand(4)).and_then(size)
                } else {
                    pointees.get(&operand(1)).and_then(|&pointee| size(pointee))
                }
                    .ok_or_else(|| anyhow::anyhow!("unknown size for callable payload %{}", operand(2)))?;
                if words > MAX_CALLABLE_PAYLOAD_WORDS {
                    oversized = Some(OversizedCallablePayload { variable: operand(2), words });
                }
                None
            }
            _ => None,
        };
        if let Some(words) = entry { sizes.insert(operand(1), words); }
    }
    if let Some(error) = oversized { return Err(error.into()); }
    graph.check()
}

mod callable_loops;

#[cfg(test)]
mod tests {
    use super::*;

    fn module(tail: &[u32]) -> Vec<u8> {
        [0x07230203, 0x00010500, 0, 3, 0, (5 << 16) | 54, 1, 2, 0xe, 1]
            .into_iter().chain(tail.iter().copied()).flat_map(u32::to_le_bytes).collect()
    }

    #[test]
    fn checks_dynamic_indices_on_both_links_only_for_payload_pointers() {
        use ::spirv::{Op, StorageClass};
        let check = |storage: StorageClass, first, second| {
            // Instruction fragments are sufficient to exercise the structural check.
            let mut words = vec![0x07230203, 0x00010500, 0, 9, 0];
            let mut inst = |op: Op, args: &[u32]| {
                words.push(((args.len() as u32 + 1) << 16) | op as u32);
                words.extend_from_slice(args);
            };
            inst(Op::TypePointer, &[1, storage as u32, 2]);
            inst(Op::Constant, &[2, 3, 0]);
            inst(Op::AccessChain, &[1, 6, 5, first]);
            if let Some(second) = second { inst(Op::InBoundsAccessChain, &[1, 7, 6, second]); }
            check_shader_shape(&words.into_iter().flat_map(u32::to_le_bytes).collect::<Vec<_>>())
        };
        for storage in [StorageClass::CallableDataKHR, StorageClass::IncomingCallableDataKHR,
            StorageClass::RayPayloadKHR, StorageClass::IncomingRayPayloadKHR, StorageClass::HitAttributeKHR] {
            assert!(check(storage, 3, Some(3)).is_ok());
            assert!(check(storage, 4, None).is_err());
            assert!(check(storage, 3, Some(4)).is_err());
        }
        assert!(check(StorageClass::Function, 3, Some(4)).is_ok());
    }

    #[test]
    fn checks_the_size_of_callable_payloads_only() {
        use ::spirv::{Op, StorageClass};
        let check = |storage: StorageClass, vectors: u32| {
            let mut words = vec![0x07230203, 0x00010500, 0, 9, 0];
            let mut inst = |op: Op, args: &[u32]| {
                words.push(((args.len() as u32 + 1) << 16) | op as u32);
                words.extend_from_slice(args);
            };
            inst(Op::TypeFloat, &[1, 32]);
            inst(Op::TypeVector, &[2, 1, 4]);
            inst(Op::TypeInt, &[3, 32, 0]);
            inst(Op::Constant, &[3, 4, vectors]);
            inst(Op::TypeArray, &[5, 2, 4]);
            inst(Op::TypeStruct, &[6, 2, 5]);
            inst(Op::TypePointer, &[7, storage as u32, 6]);
            inst(Op::Variable, &[7, 8, storage as u32]);
            check_shader_shape(&words.into_iter().flat_map(u32::to_le_bytes).collect::<Vec<_>>())
        };
        for storage in [StorageClass::CallableDataKHR, StorageClass::IncomingCallableDataKHR] {
            assert!(check(storage, 16).is_ok());
            assert!(check(storage, 17).is_err());
        }
        assert!(check(StorageClass::Private, 17).is_ok());
    }

    fn encode(instructions: &[(::spirv::Op, &[u32])]) -> Vec<u8> {
        let mut words = vec![0x07230203, 0x00010500, 0, 128, 0];
        for (op, operands) in instructions {
            words.push(((operands.len() as u32 + 1) << 16) | *op as u32);
            words.extend_from_slice(operands);
        }
        words.into_iter().flat_map(u32::to_le_bytes).collect()
    }

    #[test]
    fn unknown_or_overflowing_member_size_fails_closed() {
        use ::spirv::{Op, StorageClass};
        let storage = StorageClass::IncomingCallableDataKHR as u32;
        for member in [4, 99] {
            let bytes = encode(&[
                (Op::TypeFloat, &[1, 32]), (Op::TypeInt, &[2, 32, 0]),
                (Op::Constant, &[2, 3, u32::MAX]), (Op::TypeArray, &[4, 1, 3]),
                (Op::TypeStruct, &[5, 1, member]), (Op::TypePointer, &[6, storage, 5]),
                (Op::Variable, &[6, 7, storage]),
            ]);
            assert!(check_shader_shape(&bytes).unwrap_err().to_string().contains("unknown size"));
        }
    }

    #[test]
    fn raygen_budget_counts_inlined_sites_in_reachable_blocks() {
        use ::spirv::Op::*;
        let check = |extra: bool| {
            let mut ir: Vec<(::spirv::Op, &[u32])> = vec![
                (EntryPoint, &[5313, 1, 97]), (Function, &[80, 1, 0, 81]), (Label, &[10]),
                (FunctionCall, &[80, 20, 2]), (FunctionCall, &[80, 21, 2]),
            ];
            if extra { ir.push((ExecuteCallableKHR, &[92, 93])); }
            ir.extend_from_slice(&[
                (Return, &[]), (Label, &[12]), (ExecuteCallableKHR, &[92, 93]),
                (Return, &[]), (FunctionEnd, &[]),
                (Function, &[80, 2, 0, 81]), (Label, &[11]),
                (ExecuteCallableKHR, &[92, 93]), (ExecuteCallableKHR, &[92, 93]),
                (Return, &[]), (FunctionEnd, &[]),
            ]);
            check_shader_shape(&encode(&ir))
        };
        check(false).unwrap();
        assert!(check(true).unwrap_err().to_string().contains("5 sites"));
    }

    #[test]
    fn cloned_callable_loop_reports_both_call_sites_in_one_entry() {
        use ::spirv::Op::*;
        // Two outlined callers share one loop. A second entry alone is safe.
        let check = |second: bool, after_merge: bool| {
            let mut ir: Vec<(::spirv::Op, &[u32])> = vec![
                (EntryPoint, &[5313, 1, 97]), (EntryPoint, &[5313, 2, 98]),
                (Function, &[80, 1, 0, 81]), (Label, &[10]), (FunctionCall, &[80, 20, 3]),
            ];
            if second { ir.push((FunctionCall, &[80, 21, 4])); }
            ir.extend_from_slice(&[
                (Return, &[]), (FunctionEnd, &[]),
                (Function, &[80, 2, 0, 81]), (Label, &[11]), (FunctionCall, &[80, 22, 4]),
                (Return, &[]), (FunctionEnd, &[]),
                (Function, &[80, 3, 0, 81]), (Label, &[12]), (FunctionCall, &[80, 23, 5]),
                (Return, &[]), (FunctionEnd, &[]),
                (Function, &[80, 4, 0, 81]), (Label, &[13]), (FunctionCall, &[80, 24, 5]),
                (Return, &[]), (FunctionEnd, &[]),
                (Function, &[80, 5, 0, 81]), (Label, &[14]), (Branch, &[15]),
                (Label, &[15]), (LoopMerge, &[18, 17, 0]), (BranchConditional, &[91, 16, 18]),
                (Label, &[16]),
            ]);
            if !after_merge { ir.push((ExecuteCallableKHR, &[92, 93])); }
            ir.extend_from_slice(&[(Branch, &[17]), (Label, &[17]), (Branch, &[15]), (Label, &[18])]);
            if after_merge { ir.push((ExecuteCallableKHR, &[92, 93])); }
            ir.extend_from_slice(&[(Return, &[]), (FunctionEnd, &[])]);
            check_shader_shape(&encode(&ir))
        };
        assert!(check(false, false).is_ok());
        assert!(check(true, true).is_ok());
        let error = check(true, false).unwrap_err().to_string();
        assert!(error.contains("a -> %3") && error.contains("a -> %4") && error.contains("%5"));
    }

    #[test]
    fn stripped_inline_copies_are_compared_within_each_entry() {
        use ::spirv::Op::*;
        // Stage 32's final binary contains copies with different label IDs.
        let make = |second_call: bool| {
            let mut ops: Vec<(::spirv::Op, &[u32])> = vec![
                (EntryPoint, &[5313, 1, 97]), (Function, &[80, 1, 0, 81]), (Label, &[10]),
                (Branch, &[11]), (Label, &[11]), (LoopMerge, &[14, 13, 0]),
                (BranchConditional, &[91, 12, 14]), (Label, &[12]),
                (ExecuteCallableKHR, &[92, 93]), (Branch, &[13]), (Label, &[13]), (Branch, &[11]),
                (Label, &[14]), (Branch, &[21]), (Label, &[21]), (LoopMerge, &[24, 23, 0]),
                (BranchConditional, &[91, 22, 24]), (Label, &[22]),
            ];
            if second_call { ops.push((ExecuteCallableKHR, &[92, 93])); }
            ops.extend_from_slice(&[(Branch, &[23]), (Label, &[23]), (Branch, &[21]), (Label, &[24]),
                (Return, &[]), (FunctionEnd, &[])]);
            check_shader_shape(&encode(&ops))
        };
        assert!(make(false).is_ok());
        let error = make(true).unwrap_err().to_string();
        assert!(error.contains("loop %11") && error.contains("loop %21"));
    }

    #[test]
    fn pointer_element_and_untyped_indices_must_be_literals() {
        use ::spirv::{Op::*, StorageClass};
        let storage = StorageClass::CallableDataKHR as u32;
        for op in [PtrAccessChain, InBoundsPtrAccessChain, UntypedAccessChainKHR,
            UntypedInBoundsAccessChainKHR, UntypedPtrAccessChainKHR, UntypedInBoundsPtrAccessChainKHR] {
            let typed = matches!(op, PtrAccessChain | InBoundsPtrAccessChain);
            for (index, valid) in [(8, true), (9, false)] {
                let chain = if typed { vec![1, 5, 3, index] } else { vec![1, 5, 7, 3, index] };
                let bytes = encode(&[(TypePointer, &[1, storage, 7]), (Constant, &[7, 8, 0]),
                    (SpecConstant, &[7, 9, 0]), (op, &chain)]);
                assert_eq!(check_shader_shape(&bytes).is_ok(), valid, "{op:?}");
            }
        }
    }

    #[test]
    fn callable_compaction_follows_blocks_independent_of_binary_size() {
        use ::spirv::Op::*;

        let mut ops: Vec<(::spirv::Op, &[u32])> = vec![(Function, &[1, 2, 0, 3])];
        let indices: Vec<[u32; 1]> = (4..4 + 32_768).map(|id| [id]).collect();
        for (i, label) in indices.iter().enumerate() {
            ops.push((Label, label));
            if let Some(next) = indices.get(i + 1) {
                ops.push((Branch, next));
            } else {
                ops.push((Return, &[]));
            }
        }
        ops.push((FunctionEnd, &[]));
        let mut complex = encode(&ops);
        assert!(complex.len() < 4 * 1024 * 1024);
        assert!(callable_needs_compaction(&complex).unwrap());
        complex.push(0);
        assert!(callable_needs_compaction(&complex).is_err());

        // Large non-executable sections do not add driver control flow.
        let padding = vec![0; 60_000];
        let mut ops = vec![(SourceContinued, padding.as_slice()); 18];
        ops.extend([
            (Function, &[1, 2, 0, 3][..]),
            (Label, &[4]),
            (Return, &[]),
            (FunctionEnd, &[]),
        ]);
        let simple = encode(&ops);
        assert!(simple.len() > 4 * 1024 * 1024);
        assert!(!callable_needs_compaction(&simple).unwrap());
    }

    #[test]
    fn invalid_modules_are_rejected_before_mutation() {
        for tail in [&[0][..], &[(4 << 16) | 61, 1], &[(1 << 16) | 54]] {
            let original = module(tail);
            let mut code = original.clone();
            assert!(allow_driver_inlining(&mut code).is_err());
            assert_eq!(code, original);
        }
    }
}
