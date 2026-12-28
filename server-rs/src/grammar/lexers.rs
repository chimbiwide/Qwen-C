/// UTF-8, JSON string/number low-level FSMs, and byte classifiers shared across grammar modules.

#[inline]
pub(super) fn is_json_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\r' | b'\n')
}

#[inline]
pub(super) fn is_tool_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n')
}

#[inline]
pub(super) fn is_valid_open_param_name_byte(b: u8) -> bool {
    b.is_ascii_graphic() && b != b'>' && b != b'<'
}

/// Checks if `bytes` consists exclusively of complete valid UTF-8 characters with no `"`, `\`, or `< 0x20`.
pub(super) fn is_complete_safe_str_bytes(bytes: &[u8]) -> bool {
    if bytes.is_empty() {
        return true;
    }
    if bytes.iter().any(|&b| b < 0x20 || b == b'"' || b == b'\\') {
        return false;
    }
    std::str::from_utf8(bytes).is_ok()
}

/// Checks if `bytes` consists exclusively of complete valid UTF-8 characters with no `\n`, `<`, or `>`.
pub(super) fn is_complete_xml_safe_bytes(bytes: &[u8]) -> bool {
    if bytes.is_empty() {
        return true;
    }
    if bytes.iter().any(|&b| b == b'\n' || b == b'<' || b == b'>') {
        return false;
    }
    std::str::from_utf8(bytes).is_ok()
}

/// Checks if `bytes` is a valid UTF-8 prefix starting from `Utf8Expect::Ready` (may end mid-codepoint).
pub(super) fn is_valid_utf8_prefix(bytes: &[u8]) -> bool {
    let mut u = Utf8Expect::Ready;
    for &b in bytes {
        if !step_utf8(&mut u, b) {
            return false;
        }
    }
    true
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Utf8Expect {
    Ready,
    Cont {
        rem: u8,
        min_next: u8,
        max_next: u8,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum StrEsc {
    Normal,
    Backslash,
    Hex(u8), // remaining hex digits: 4..=1
}

pub(super) enum StrByteStep {
    Continue,
    CloseQuote,
    Invalid,
}

#[inline]
pub(super) fn step_utf8(utf8: &mut Utf8Expect, b: u8) -> bool {
    match *utf8 {
        Utf8Expect::Ready => {
            if b < 0x80 {
                true
            } else if (0xC2..=0xDF).contains(&b) {
                *utf8 = Utf8Expect::Cont {
                    rem: 1,
                    min_next: 0x80,
                    max_next: 0xBF,
                };
                true
            } else if b == 0xE0 {
                *utf8 = Utf8Expect::Cont {
                    rem: 2,
                    min_next: 0xA0,
                    max_next: 0xBF,
                };
                true
            } else if (0xE1..=0xEC).contains(&b) || (0xEE..=0xEF).contains(&b) {
                *utf8 = Utf8Expect::Cont {
                    rem: 2,
                    min_next: 0x80,
                    max_next: 0xBF,
                };
                true
            } else if b == 0xED {
                *utf8 = Utf8Expect::Cont {
                    rem: 2,
                    min_next: 0x80,
                    max_next: 0x9F,
                };
                true
            } else if b == 0xF0 {
                *utf8 = Utf8Expect::Cont {
                    rem: 3,
                    min_next: 0x90,
                    max_next: 0xBF,
                };
                true
            } else if (0xF1..=0xF3).contains(&b) {
                *utf8 = Utf8Expect::Cont {
                    rem: 3,
                    min_next: 0x80,
                    max_next: 0xBF,
                };
                true
            } else if b == 0xF4 {
                *utf8 = Utf8Expect::Cont {
                    rem: 3,
                    min_next: 0x80,
                    max_next: 0x8F,
                };
                true
            } else {
                false
            }
        }
        Utf8Expect::Cont {
            rem,
            min_next,
            max_next,
        } => {
            if b < min_next || b > max_next {
                return false;
            }
            if rem == 1 {
                *utf8 = Utf8Expect::Ready;
            } else {
                *utf8 = Utf8Expect::Cont {
                    rem: rem - 1,
                    min_next: 0x80,
                    max_next: 0xBF,
                };
            }
            true
        }
    }
}

#[inline]
pub(super) fn step_json_string_byte(esc: &mut StrEsc, utf8: &mut Utf8Expect, b: u8) -> StrByteStep {
    if !matches!(*utf8, Utf8Expect::Ready) {
        return if step_utf8(utf8, b) {
            StrByteStep::Continue
        } else {
            StrByteStep::Invalid
        };
    }
    match *esc {
        StrEsc::Normal => {
            if b == b'"' {
                StrByteStep::CloseQuote
            } else if b == b'\\' {
                *esc = StrEsc::Backslash;
                StrByteStep::Continue
            } else if b < 0x20 {
                StrByteStep::Invalid
            } else if step_utf8(utf8, b) {
                StrByteStep::Continue
            } else {
                StrByteStep::Invalid
            }
        }
        StrEsc::Backslash => match b {
            b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => {
                *esc = StrEsc::Normal;
                StrByteStep::Continue
            }
            b'u' => {
                *esc = StrEsc::Hex(4);
                StrByteStep::Continue
            }
            _ => StrByteStep::Invalid,
        },
        StrEsc::Hex(rem) => {
            if b.is_ascii_hexdigit() {
                *esc = if rem == 1 {
                    StrEsc::Normal
                } else {
                    StrEsc::Hex(rem - 1)
                };
                StrByteStep::Continue
            } else {
                StrByteStep::Invalid
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum NumState {
    AfterMinus,
    AfterZero,
    InInt,
    AfterDot,
    InFrac,
    AfterExp,
    AfterExpSign,
    InExp,
}

impl NumState {
    #[inline]
    pub(super) fn can_finish(self) -> bool {
        matches!(
            self,
            NumState::AfterZero | NumState::InInt | NumState::InFrac | NumState::InExp
        )
    }

    #[inline]
    pub(super) fn step_digit_or_part(self, allow_frac_exp: bool, b: u8) -> Option<NumState> {
        match self {
            NumState::AfterMinus => match b {
                b'0' => Some(NumState::AfterZero),
                b'1'..=b'9' => Some(NumState::InInt),
                _ => None,
            },
            NumState::AfterZero => {
                if allow_frac_exp {
                    match b {
                        b'.' => Some(NumState::AfterDot),
                        b'e' | b'E' => Some(NumState::AfterExp),
                        _ => None,
                    }
                } else {
                    None
                }
            }
            NumState::InInt => match b {
                b'0'..=b'9' => Some(NumState::InInt),
                b'.' if allow_frac_exp => Some(NumState::AfterDot),
                b'e' | b'E' if allow_frac_exp => Some(NumState::AfterExp),
                _ => None,
            },
            NumState::AfterDot => match b {
                b'0'..=b'9' => Some(NumState::InFrac),
                _ => None,
            },
            NumState::InFrac => match b {
                b'0'..=b'9' => Some(NumState::InFrac),
                b'e' | b'E' => Some(NumState::AfterExp),
                _ => None,
            },
            NumState::AfterExp => match b {
                b'+' | b'-' => Some(NumState::AfterExpSign),
                b'0'..=b'9' => Some(NumState::InExp),
                _ => None,
            },
            NumState::AfterExpSign => match b {
                b'0'..=b'9' => Some(NumState::InExp),
                _ => None,
            },
            NumState::InExp => match b {
                b'0'..=b'9' => Some(NumState::InExp),
                _ => None,
            },
        }
    }
}
