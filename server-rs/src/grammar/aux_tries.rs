/// Compact Property Bitset + Literal/Key Tries for JSON Schema & ToolChoice.

pub(super) const MAX_STRICT_TOOL_PARAMS: usize = 64;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) enum PropBitSet {
    Inline(u64, u64),
    Heap(Box<[u64]>),
}

impl PropBitSet {
    pub(super) fn empty(num_props: usize) -> Self {
        if num_props <= 128 {
            PropBitSet::Inline(0, 0)
        } else {
            PropBitSet::Heap(vec![0u64; num_props.div_ceil(64)].into_boxed_slice())
        }
    }

    pub(super) fn all_n(num_props: usize) -> Self {
        let mut s = Self::empty(num_props);
        for i in 0..num_props {
            s.set(i);
        }
        s
    }

    #[inline]
    pub(super) fn set(&mut self, i: usize) {
        match self {
            PropBitSet::Inline(lo, hi) => {
                if i < 64 {
                    *lo |= 1u64 << i;
                } else if i < 128 {
                    *hi |= 1u64 << (i - 64);
                }
            }
            PropBitSet::Heap(words) => {
                let w = i >> 6;
                if w < words.len() {
                    words[w] |= 1u64 << (i & 63);
                }
            }
        }
    }

    #[inline]
    pub(super) fn contains(&self, i: usize) -> bool {
        match self {
            PropBitSet::Inline(lo, hi) => {
                if i < 64 {
                    ((*lo >> i) & 1) != 0
                } else if i < 128 {
                    ((*hi >> (i - 64)) & 1) != 0
                } else {
                    false
                }
            }
            PropBitSet::Heap(words) => {
                let w = i >> 6;
                if w < words.len() {
                    ((words[w] >> (i & 63)) & 1) != 0
                } else {
                    false
                }
            }
        }
    }

    #[inline]
    pub(super) fn contains_all(&self, req: &PropBitSet) -> bool {
        match (self, req) {
            (PropBitSet::Inline(a0, a1), PropBitSet::Inline(r0, r1)) => {
                (a0 & r0) == *r0 && (a1 & r1) == *r1
            }
            (PropBitSet::Heap(a), PropBitSet::Heap(r)) => {
                a.iter().zip(r.iter()).all(|(&aw, &rw)| (aw & rw) == rw)
            }
            _ => false,
        }
    }

    #[inline]
    pub(super) fn has_unseen_in(&self, reachable: &PropBitSet) -> bool {
        match (self, reachable) {
            (PropBitSet::Inline(s0, s1), PropBitSet::Inline(r0, r1)) => {
                (r0 & !s0) != 0 || (r1 & !s1) != 0
            }
            (PropBitSet::Heap(s), PropBitSet::Heap(r)) => {
                s.iter().zip(r.iter()).any(|(&sw, &rw)| (rw & !sw) != 0)
            }
            _ => false,
        }
    }
}

#[derive(Clone, Debug)]
pub(super) struct KeyTrieNode {
    pub(super) edges: Vec<(u8, u32)>, // sorted by byte
    pub(super) reachable: PropBitSet,
    pub(super) terminal_prop: Option<u32>,
}

#[derive(Clone, Debug)]
pub(super) struct KeyTrie {
    pub(super) nodes: Vec<KeyTrieNode>,
}

impl KeyTrie {
    pub(super) fn build(keys_after_open_quote: &[Vec<u8>]) -> Self {
        let n_props = keys_after_open_quote.len();
        let mut nodes = vec![KeyTrieNode {
            edges: Vec::new(),
            reachable: PropBitSet::empty(n_props),
            terminal_prop: None,
        }];
        for (prop_idx, key_bytes) in keys_after_open_quote.iter().enumerate() {
            let mut cur = 0usize;
            nodes[cur].reachable.set(prop_idx);
            for &b in key_bytes {
                let next = match nodes[cur].edges.binary_search_by_key(&b, |&(eb, _)| eb) {
                    Ok(pos) => nodes[cur].edges[pos].1 as usize,
                    Err(pos) => {
                        let nid = nodes.len() as u32;
                        nodes.push(KeyTrieNode {
                            edges: Vec::new(),
                            reachable: PropBitSet::empty(n_props),
                            terminal_prop: None,
                        });
                        nodes[cur].edges.insert(pos, (b, nid));
                        nid as usize
                    }
                };
                cur = next;
                nodes[cur].reachable.set(prop_idx);
            }
            nodes[cur].terminal_prop = Some(prop_idx as u32);
        }
        Self { nodes }
    }

    #[inline]
    pub(super) fn step(&self, node: u32, b: u8, seen: &PropBitSet) -> Option<u32> {
        let n = &self.nodes[node as usize];
        let pos = n.edges.binary_search_by_key(&b, |&(eb, _)| eb).ok()?;
        let child = n.edges[pos].1;
        if seen.has_unseen_in(&self.nodes[child as usize].reachable) {
            Some(child)
        } else {
            None
        }
    }
}

#[derive(Clone, Debug)]
pub(super) struct LiteralTrieNode {
    pub(super) edges: Vec<(u8, u32)>, // sorted by byte
    pub(super) is_terminal: bool,
}

#[derive(Clone, Debug)]
pub(super) struct LiteralTrie {
    pub(super) nodes: Vec<LiteralTrieNode>,
}

impl LiteralTrie {
    pub(super) fn build(literals: &[Vec<u8>]) -> Self {
        let mut nodes = vec![LiteralTrieNode {
            edges: Vec::new(),
            is_terminal: false,
        }];
        for lit in literals {
            let mut cur = 0usize;
            for &b in lit {
                let next = match nodes[cur].edges.binary_search_by_key(&b, |&(eb, _)| eb) {
                    Ok(pos) => nodes[cur].edges[pos].1 as usize,
                    Err(pos) => {
                        let nid = nodes.len() as u32;
                        nodes.push(LiteralTrieNode {
                            edges: Vec::new(),
                            is_terminal: false,
                        });
                        nodes[cur].edges.insert(pos, (b, nid));
                        nid as usize
                    }
                };
                cur = next;
            }
            nodes[cur].is_terminal = true;
        }
        Self { nodes }
    }

    #[inline]
    pub(super) fn step(&self, node: u32, b: u8) -> Option<u32> {
        let n = &self.nodes[node as usize];
        let pos = n.edges.binary_search_by_key(&b, |&(eb, _)| eb).ok()?;
        Some(n.edges[pos].1)
    }
}

#[derive(Clone, Debug)]
pub(super) struct TaggedTrieNode {
    pub(super) edges: Vec<(u8, u32)>, // sorted by byte
    pub(super) terminal_tag: Option<u32>,
}

#[derive(Clone, Debug)]
pub(super) struct TaggedLiteralTrie {
    pub(super) nodes: Vec<TaggedTrieNode>,
}

impl TaggedLiteralTrie {
    pub(super) fn build(literals: &[(Vec<u8>, u32)]) -> Self {
        let mut nodes = vec![TaggedTrieNode {
            edges: Vec::new(),
            terminal_tag: None,
        }];
        for (lit, tag) in literals {
            let mut cur = 0usize;
            for &b in lit {
                let next = match nodes[cur].edges.binary_search_by_key(&b, |&(eb, _)| eb) {
                    Ok(pos) => nodes[cur].edges[pos].1 as usize,
                    Err(pos) => {
                        let nid = nodes.len() as u32;
                        nodes.push(TaggedTrieNode {
                            edges: Vec::new(),
                            terminal_tag: None,
                        });
                        nodes[cur].edges.insert(pos, (b, nid));
                        nid as usize
                    }
                };
                cur = next;
            }
            if nodes[cur].terminal_tag.is_none() {
                nodes[cur].terminal_tag = Some(*tag);
            }
        }
        Self { nodes }
    }

    #[inline]
    pub(super) fn step(&self, node: u32, b: u8) -> Option<u32> {
        let n = &self.nodes[node as usize];
        let pos = n.edges.binary_search_by_key(&b, |&(eb, _)| eb).ok()?;
        Some(n.edges[pos].1)
    }
}

#[derive(Clone, Debug)]
pub(super) struct ParamTrieNode {
    pub(super) edges: Vec<(u8, u32)>, // sorted by byte
    pub(super) reachable_mask: u64,
    pub(super) terminal_param: Option<u8>,
}

#[derive(Clone, Debug)]
pub(super) struct ParamKeyTrie {
    pub(super) nodes: Vec<ParamTrieNode>,
}

impl ParamKeyTrie {
    pub(super) fn build(param_names: &[String]) -> Self {
        let mut nodes = vec![ParamTrieNode {
            edges: Vec::new(),
            reachable_mask: 0,
            terminal_param: None,
        }];
        for (idx, name) in param_names.iter().enumerate() {
            debug_assert!(idx < MAX_STRICT_TOOL_PARAMS);
            let bit = 1u64 << idx;
            let mut cur = 0usize;
            nodes[cur].reachable_mask |= bit;
            for &b in name.as_bytes().iter().chain(std::iter::once(&b'>')) {
                let next = match nodes[cur].edges.binary_search_by_key(&b, |&(eb, _)| eb) {
                    Ok(pos) => nodes[cur].edges[pos].1 as usize,
                    Err(pos) => {
                        let nid = nodes.len() as u32;
                        nodes.push(ParamTrieNode {
                            edges: Vec::new(),
                            reachable_mask: 0,
                            terminal_param: None,
                        });
                        nodes[cur].edges.insert(pos, (b, nid));
                        nid as usize
                    }
                };
                cur = next;
                nodes[cur].reachable_mask |= bit;
            }
            nodes[cur].terminal_param = Some(idx as u8);
        }
        Self { nodes }
    }

    #[inline]
    pub(super) fn step_unseen(&self, node: u32, b: u8, seen_mask: u64) -> Option<u32> {
        let n = &self.nodes[node as usize];
        let pos = n.edges.binary_search_by_key(&b, |&(eb, _)| eb).ok()?;
        let child = n.edges[pos].1;
        if (self.nodes[child as usize].reachable_mask & !seen_mask) != 0 {
            Some(child)
        } else {
            None
        }
    }

    #[inline]
    pub(super) fn step_raw(&self, node: u32, b: u8) -> Option<u32> {
        let n = &self.nodes[node as usize];
        let pos = n.edges.binary_search_by_key(&b, |&(eb, _)| eb).ok()?;
        Some(n.edges[pos].1)
    }
}
