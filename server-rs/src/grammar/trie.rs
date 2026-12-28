/// Compact Radix Byte Trie (over 248,320-token vocabulary or quote suffixes) and bitmask ops.

use super::lexers::{is_complete_safe_str_bytes, is_complete_xml_safe_bytes};

const FLAG_SUBTREE_STR_SAFE: u16 = 1;
const FLAG_SUBTREE_XML_SAFE: u16 = 2;

#[inline]
pub(super) fn set_bit(mask: &mut [u32], tok_id: u32) {
    let idx = (tok_id as usize) >> 5;
    if idx < mask.len() {
        mask[idx] |= 1u32 << (tok_id & 31);
    }
}

#[inline]
pub(super) fn get_bit(mask: &[u32], tok_id: i32) -> bool {
    if tok_id < 0 {
        return false;
    }
    let t = tok_id as usize;
    let idx = t >> 5;
    if idx < mask.len() {
        ((mask[idx] >> (t & 31)) & 1) != 0
    } else {
        false
    }
}

#[inline]
pub(super) fn or_mask(dst: &mut [u32], src: &[u32]) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d |= s;
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct TrieNode {
    /// Range in `dfs_tok_ids` for tokens terminating at this exact node.
    term_start: u32,
    term_count: u16,
    flags: u16,
    /// Range in `dfs_tok_ids` for ALL tokens in this subtree (used for O(1)-per-token bulk mark).
    sub_start: u32,
    sub_end: u32,
    /// Range in `edges` (sorted by `first_byte`).
    edge_start: u32,
    edge_count: u16,
}

impl TrieNode {
    #[inline]
    pub(super) fn is_subtree_str_safe(&self) -> bool {
        (self.flags & FLAG_SUBTREE_STR_SAFE) != 0
    }

    #[inline]
    pub(super) fn is_subtree_xml_safe(&self) -> bool {
        (self.flags & FLAG_SUBTREE_XML_SAFE) != 0
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct TrieEdge {
    pub(super) first_byte: u8,
    tail_len: u16,
    tail_off: u32,
    pub(super) child: u32,
}

pub(super) struct RadixByteTrie {
    pub(super) nodes: Vec<TrieNode>,
    edges: Vec<TrieEdge>,
    edge_arena: Vec<u8>,
    dfs_tok_ids: Vec<u32>,
}

impl RadixByteTrie {
    pub(super) fn build(mut entries: Vec<(u32, &[u8])>) -> Self {
        entries.sort_unstable_by(|a, b| a.1.cmp(b.1).then_with(|| a.0.cmp(&b.0)));
        let dfs_tok_ids: Vec<u32> = entries.iter().map(|&(tid, _)| tid).collect();

        if entries.is_empty() {
            return Self {
                nodes: vec![TrieNode {
                    term_start: 0,
                    term_count: 0,
                    flags: FLAG_SUBTREE_STR_SAFE | FLAG_SUBTREE_XML_SAFE,
                    sub_start: 0,
                    sub_end: 0,
                    edge_start: 0,
                    edge_count: 0,
                }],
                edges: Vec::new(),
                edge_arena: Vec::new(),
                dfs_tok_ids,
            };
        }

        let est_nodes = (entries.len() * 3) / 2 + 16;
        let mut nodes = Vec::with_capacity(est_nodes);
        let mut edges = Vec::with_capacity(est_nodes);
        let mut edge_arena = Vec::with_capacity(entries.len() * 4);

        fn build_rec(
            entries: &[(u32, &[u8])],
            lo: usize,
            hi: usize,
            depth: usize,
            nodes: &mut Vec<TrieNode>,
            edges: &mut Vec<TrieEdge>,
            edge_arena: &mut Vec<u8>,
        ) -> (u32, bool, bool) {
            let node_id = nodes.len() as u32;
            nodes.push(TrieNode {
                term_start: lo as u32,
                term_count: 0,
                flags: 0,
                sub_start: lo as u32,
                sub_end: hi as u32,
                edge_start: 0,
                edge_count: 0,
            });

            let mut cur = lo;
            while cur < hi && entries[cur].1.len() == depth {
                cur += 1;
            }
            let term_count = cur - lo;

            let mut local_edges: Vec<TrieEdge> = Vec::new();
            let mut all_children_safe = true;
            let mut all_children_xml_safe = true;

            while cur < hi {
                let first_byte = entries[cur].1[depth];
                let r_lo = cur;
                cur += 1;
                while cur < hi && entries[cur].1[depth] == first_byte {
                    cur += 1;
                }
                let r_hi = cur;

                // Because `entries` is sorted, LCP of [r_lo..r_hi) equals LCP of first and last.
                let a = &entries[r_lo].1[depth..];
                let b = &entries[r_hi - 1].1[depth..];
                let mut lcp = 1usize;
                let max_lcp = a.len().min(b.len()).min(u16::MAX as usize);
                while lcp < max_lcp && a[lcp] == b[lcp] {
                    lcp += 1;
                }

                let edge_bytes = &a[..lcp];
                let edge_safe = is_complete_safe_str_bytes(edge_bytes);
                let edge_xml_safe = is_complete_xml_safe_bytes(edge_bytes);
                let tail_off = edge_arena.len() as u32;
                let tail_len = (lcp - 1) as u16;
                if tail_len > 0 {
                    edge_arena.extend_from_slice(&edge_bytes[1..]);
                }

                let (child_id, child_safe, child_xml_safe) =
                    build_rec(entries, r_lo, r_hi, depth + lcp, nodes, edges, edge_arena);
                if !(edge_safe && child_safe) {
                    all_children_safe = false;
                }
                if !(edge_xml_safe && child_xml_safe) {
                    all_children_xml_safe = false;
                }
                local_edges.push(TrieEdge {
                    first_byte,
                    tail_len,
                    tail_off,
                    child: child_id,
                });
            }

            let edge_start = edges.len() as u32;
            let edge_count = local_edges.len() as u16;
            edges.extend_from_slice(&local_edges);

            let n = &mut nodes[node_id as usize];
            n.term_count = term_count.min(u16::MAX as usize) as u16;
            n.edge_start = edge_start;
            n.edge_count = edge_count;
            if all_children_safe {
                n.flags |= FLAG_SUBTREE_STR_SAFE;
            }
            if all_children_xml_safe {
                n.flags |= FLAG_SUBTREE_XML_SAFE;
            }
            (node_id, all_children_safe, all_children_xml_safe)
        }

        build_rec(
            &entries,
            0,
            entries.len(),
            0,
            &mut nodes,
            &mut edges,
            &mut edge_arena,
        );

        nodes.shrink_to_fit();
        edges.shrink_to_fit();
        edge_arena.shrink_to_fit();

        Self {
            nodes,
            edges,
            edge_arena,
            dfs_tok_ids,
        }
    }

    #[inline]
    pub(super) fn node_edges(&self, node: &TrieNode) -> &[TrieEdge] {
        let s = node.edge_start as usize;
        &self.edges[s..s + (node.edge_count as usize)]
    }

    #[inline]
    pub(super) fn edge_tail(&self, e: &TrieEdge) -> &[u8] {
        if e.tail_len == 0 {
            &[]
        } else {
            let s = e.tail_off as usize;
            &self.edge_arena[s..s + (e.tail_len as usize)]
        }
    }

    #[inline]
    pub(super) fn mark_terminals(&self, node: &TrieNode, mask: &mut [u32]) {
        if node.term_count > 0 {
            let s = node.term_start as usize;
            let e = s + (node.term_count as usize);
            for &tid in &self.dfs_tok_ids[s..e] {
                set_bit(mask, tid);
            }
        }
    }

    #[inline]
    pub(super) fn mark_subtree(&self, node: &TrieNode, mask: &mut [u32]) {
        let s = node.sub_start as usize;
        let e = node.sub_end as usize;
        for &tid in &self.dfs_tok_ids[s..e] {
            set_bit(mask, tid);
        }
    }
}
