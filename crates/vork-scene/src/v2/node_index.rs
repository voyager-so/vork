//! Source addresses shared by structural validation and track resolution.
use super::Node;
use std::collections::HashMap;

#[derive(Default)]
pub(super) struct NodeIndex<'a> {
    pub nodes: Vec<&'a Node>,
    pub names: HashMap<&'a str, usize>,
    /// First address after the subtree, so a parent's children can be walked without a lookup.
    pub end: Vec<usize>,
}

impl<'a> NodeIndex<'a> {
    pub fn push(&mut self, node: &'a Node) -> (usize, bool) {
        let id = self.nodes.len();
        self.nodes.push(node);
        self.end.push(id + 1);
        let unique = node.name.is_empty() || self.names.insert(&node.name, id).is_none();
        (id, unique)
    }

    pub fn get(&self, name: &str) -> Option<&&'a Node> {
        self.names.get(name).map(|&id| &self.nodes[id])
    }

    /// Name ordering affects only which cycle is printed. Sort byte prefixes in
    /// linear time even when many authored names share a long prefix.
    pub fn ordered_names(&self) -> Vec<usize> {
        let mut ids: Vec<_> = self.names.values().copied().collect();
        let mut scratch = vec![0; ids.len()];
        let mut pending = vec![(0, ids.len(), 0)];
        while let Some((start, end, byte)) = pending.pop() {
            if end - start <= 16 {
                ids[start..end].sort_unstable_by_key(|&id| &self.nodes[id].name.as_bytes()[byte..]);
                continue;
            }
            let bucket = |id: usize| {
                self.nodes[id]
                    .name
                    .as_bytes()
                    .get(byte)
                    .map_or(0, |v| usize::from(*v) + 1)
            };
            let mut counts = [0; 257];
            for &id in &ids[start..end] {
                counts[bucket(id)] += 1;
            }
            let mut next = [0; 257];
            let mut at = start;
            for (key, &count) in counts.iter().enumerate() {
                next[key] = at;
                if key != 0 && count > 1 {
                    pending.push((at, at + count, byte + 1));
                }
                at += count;
            }
            for &id in &ids[start..end] {
                let place = &mut next[bucket(id)];
                scratch[*place] = id;
                *place += 1;
            }
            ids[start..end].copy_from_slice(&scratch[start..end]);
        }
        ids
    }
}

impl<'a> std::ops::Index<&str> for NodeIndex<'a> {
    type Output = &'a Node;
    fn index(&self, name: &str) -> &Self::Output {
        &self.nodes[self.names[name]]
    }
}

impl NodeIndex<'_> {
    /// First possible cycle in the authored references, in diagnostic order.
    /// The drawing graph then checks whether those edges read pixels or geometry.
    pub fn possible_cycle(&self, references: &[[Option<usize>; 2]]) -> Option<usize> {
        let mut states = vec![0u8; self.nodes.len()];
        let mut stack = Vec::new();
        for root in self.ordered_names() {
            if states[root] == 2 {
                continue;
            }
            stack.push((root, false));
            while let Some((id, exiting)) = stack.pop() {
                let state = &mut states[id];
                if exiting {
                    *state = 2;
                    continue;
                }
                match *state {
                    1 => return Some(id),
                    2 => continue,
                    _ => {}
                }
                *state = 1;
                stack.push((id, true));
                let mut child = id + 1;
                while child < self.end[id] {
                    stack.push((child, false));
                    child = self.end[child];
                }
                // LIFO preserves the original order: mask, clip, then children from last to first.
                stack.extend(
                    references[id]
                        .iter()
                        .flatten()
                        .map(|&target| (target, false)),
                );
            }
        }
        None
    }

}

#[cfg(test)]
mod tests {
    use super::super::Scene;
    use serde_json::json;

    #[test]
    fn forward_edges_keep_lexical_root_and_reverse_sibling_error_order() {
        let prefix = "é".repeat(12);
        let mut nodes: Vec<_> = (0..42)
            .rev()
            .map(|i| json!({"name":format!("{prefix}{i:02}")}))
            .collect();
        let names: Vec<_> = nodes
            .iter()
            .map(|n| n["name"].as_str().unwrap().to_owned())
            .collect();
        nodes[41]["mask"] = json!(names[2]);
        nodes[41]["clip-path"] = json!(names[0]);
        nodes[0]["mask"] = json!(names[0]);
        let first = format!("{prefix}child-first");
        let last = format!("{prefix}child-last");
        nodes[2]["children"] = json!([{"name":first,"mask":first}, {"name":last,"mask":last}]);
        let doc = json!({"version":2,"composition":{"space":"2d"},"nodes":nodes});
        let error = Scene::from_json(&serde_json::to_vec(&doc).unwrap()).unwrap_err();
        assert!(
            format!("{error:#}")
                .contains(&format!("dependency cycle at node \"{prefix}child-last\""))
        );
    }
}
