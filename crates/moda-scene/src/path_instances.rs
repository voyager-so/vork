//! Static solid fills sharing one placement, in painter order.
use std::sync::Arc;

pub type Record = [u32; 4];

/// Adjacent ordinals in one immutable allocation. GPU bindings can share these
/// allocations across plans, including when both revisions are still in flight.
#[derive(Clone, Debug)]
pub struct RecordSpan {
    pub storage: Arc<Vec<Record>>,
    pub offset: usize,
    pub len: usize,
}

impl RecordSpan {
    pub fn records(&self) -> &[Record] {
        &self.storage[self.offset..self.offset + self.len]
    }
}

#[derive(Clone, Debug)]
pub struct OrderedRecords {
    pub spans: Vec<RecordSpan>,
    len: usize,
}

impl OrderedRecords {
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn iter(&self) -> impl Iterator<Item = &Record> {
        self.spans.iter().flat_map(|span| span.records())
    }

    fn retain(records: Vec<Record>, old: Option<&Self>) -> Self {
        let len = records.len();
        let packed = |records| Self {
            spans: vec![RecordSpan {
                storage: Arc::new(records),
                offset: 0,
                len,
            }],
            len,
        };
        let Some(old) = old.filter(|old| old.len == len) else {
            return packed(records);
        };
        // Compare on binding-aligned boundaries. Keep each uninterrupted sequence
        // of unchanged pages in its original allocation and pack adjacent edits.
        const PAGE: usize = 4096;
        let mut spans = Vec::new();
        let mut ordinal = 0;
        let mut dirty = None;
        for prior in &old.spans {
            let mut same = None;
            for (i, page) in prior.records().chunks(PAGE).enumerate() {
                let offset = i * PAGE;
                if records[ordinal..ordinal + page.len()] == *page {
                    if let Some(first) = dirty.take() {
                        spans.push(RecordSpan {
                            storage: Arc::new(records[first..ordinal].to_vec()),
                            offset: 0,
                            len: ordinal - first,
                        });
                    }
                    same.get_or_insert(offset);
                } else {
                    if let Some(first) = same.take() {
                        spans.push(RecordSpan {
                            storage: prior.storage.clone(),
                            offset: prior.offset + first,
                            len: offset - first,
                        });
                    }
                    dirty.get_or_insert(ordinal);
                }
                ordinal += page.len();
            }
            if let Some(first) = same {
                spans.push(RecordSpan {
                    storage: prior.storage.clone(),
                    offset: prior.offset + first,
                    len: prior.len - first,
                });
            }
        }
        if let Some(first) = dirty {
            if first == 0 {
                return packed(records);
            }
            spans.push(RecordSpan {
                storage: Arc::new(records[first..].to_vec()),
                offset: 0,
                len: len - first,
            });
        }
        // A span keeps its whole backing alive on both host and device. Repack
        // a fragmented history while this revision still owns the input vector.
        let mut seen = std::collections::HashSet::new();
        let capacity: usize = spans.iter()
            .filter(|span| seen.insert(Arc::as_ptr(&span.storage)))
            .map(|span| span.storage.capacity())
            .sum();
        if capacity > len.saturating_mul(2) {
            return packed(records);
        }
        Self { spans, len }
    }
}

impl PartialEq for OrderedRecords {
    fn eq(&self, other: &Self) -> bool {
        self.len == other.len
            && (self.spans.len() == other.spans.len()
                && self.spans.iter().zip(&other.spans).all(|(a, b)| {
                    a.offset == b.offset && a.len == b.len && Arc::ptr_eq(&a.storage, &b.storage)
                })
                || self.iter().eq(other.iter()))
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct PathInstances {
    pub positions: Arc<Vec<[f32; 2]>>,
    /// First vertex and vertex count in the original tessellator's triangle stream.
    pub meshes: Arc<Vec<[u32; 2]>>,
    pub colors: Arc<Vec<[f32; 4]>>,
    /// Local translation (two f32 bit patterns), mesh and color index.
    pub occurrences: OrderedRecords,
    pub bounds: [f32; 4],
}

fn retain<T: PartialEq>(values: Vec<T>, previous: Option<&Arc<Vec<T>>>) -> Arc<Vec<T>> {
    if let Some(previous) = previous.filter(|previous| previous.as_slice() == values) {
        previous.clone()
    } else {
        Arc::new(values)
    }
}

impl PathInstances {
    pub fn new(
        positions: Vec<[f32; 2]>,
        meshes: Vec<[u32; 2]>,
        colors: Vec<[f32; 4]>,
        records: Vec<Record>,
        bounds: [f32; 4],
        previous: Option<&Arc<Self>>,
    ) -> Arc<Self> {
        let run = Self {
            positions: retain(positions, previous.map(|p| &p.positions)),
            meshes: retain(meshes, previous.map(|p| &p.meshes)),
            colors: retain(colors, previous.map(|p| &p.colors)),
            occurrences: OrderedRecords::retain(records, previous.map(|p| &p.occurrences)),
            bounds,
        };
        if let Some(old) = previous.filter(|old| ***old == run) {
            old.clone()
        } else {
            Arc::new(run)
        }
    }

    /// Bounds of the drawn fill triangles. A range has translation-only placement.
    /// Compose each origin before rounding, exactly as for an individual path.
    pub fn world_extents(
        &self,
        parent: [f64; 2],
        mut member: impl FnMut(usize, [f64; 4]),
    ) -> Option<[f64; 4]> {
        use crate::transform::TransformedExtent;
        let identity = crate::transform::MODEL_IDENTITY;
        // Every model in this range is a translation. Its extrema are attained
        // at the local extrema, which are exact f32 vertices on each axis.
        let meshes: Vec<_> = self.meshes.iter().map(|&[start, count]| {
            let mut extent = TransformedExtent::default();
            for &[x, y] in &self.positions[start as usize..(start + count) as usize] {
                extent.add(&identity, x, y);
            }
            extent.bounds().map(|b| b.map(|v| v as f32))
        }).collect();
        let mut all = TransformedExtent::default();
        for (ordinal, &[x, y, mesh, _]) in self.occurrences.iter().enumerate() {
            let mut model = identity;
            model[12] = (parent[0] + f64::from(f32::from_bits(x))) as f32;
            model[13] = (parent[1] + f64::from(f32::from_bits(y))) as f32;
            let Some([l, t, r, b]) = meshes[mesh as usize] else { continue };
            let mut extent = TransformedExtent::default();
            extent.add(&model, l, t);
            extent.add(&model, r, b);
            if let Some(bounds) = extent.bounds() {
                member(ordinal, bounds);
                all.include(bounds);
            }
        }
        all.bounds()
    }

    pub fn fingerprint(&self) -> u64 {
        use std::hash::{DefaultHasher, Hash, Hasher};
        let mut hash = DefaultHasher::new();
        self.occurrences.len().hash(&mut hash);
        for record in self.occurrences.iter() {
            record.hash(&mut hash);
        }
        self.meshes.hash(&mut hash);
        for p in self.positions.iter() {
            p.map(f32::to_bits).hash(&mut hash);
        }
        for c in self.colors.iter() {
            c.map(f32::to_bits).hash(&mut hash);
        }
        hash.finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn successive_suffix_edits_bound_live_backings() {
        let mut records = vec![[0; 4]; 32 * 4096];
        let mut live = OrderedRecords::retain(records.clone(), None);
        for page in 1..32 {
            records[page * 4096..].fill([page as u32; 4]);
            live = OrderedRecords::retain(records.clone(), Some(&live));
            let mut seen = std::collections::HashSet::new();
            let capacity: usize = live.spans.iter()
                .filter(|span| seen.insert(Arc::as_ptr(&span.storage)))
                .map(|span| span.storage.capacity())
                .sum();
            assert!(capacity <= 2 * records.len());
            assert!(live.iter().copied().eq(records.iter().copied()));
        }
    }

}
