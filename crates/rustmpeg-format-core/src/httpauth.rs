//! `libavformat/httpauth.c` + `libavformat/httpauth.h` -- HTTP authentication
//! state handling (FFmpeg release/9.1).
//!
//! Ported literally:
//! - [`HTTPAuthState`], [`DigestParams`], [`HTTP_AUTH_NONE`],
//!   [`HTTP_AUTH_BASIC`], [`HTTP_AUTH_DIGEST`] (`httpauth.h`)
//! - [`ff_http_auth_handle_header`] (`ff_http_auth_handle_header`)
//! - [`ff_http_auth_create_response`] (`ff_http_auth_create_response`)
//! - the static helpers `handle_basic_params`, `handle_digest_params`,
//!   `handle_digest_update`, `choose_qop`, `update_hash_strings`,
//!   `make_digest_auth`
//!
//! This module is pure CPU: it parses `WWW-Authenticate` /
//! `Authentication-Info` headers and formats an `Authorization` header; no
//! socket or URL is opened.
//!
//! # Supporting helpers
//!
//! * `ff_parse_key_value()` (`libavformat/utils.c`) is reproduced here as
//!   [`ff_parse_key_value`]. `crate::utils` documents skipping it because of
//!   its C callback ABI; this Rust version returns the parsed key/value pairs
//!   and the callbacks of `httpauth.c` apply the C buffer truncation and
//!   NUL-termination rules when copying each pair into the fixed-size fields.
//! * `ff_data_to_hex()` (`libavformat/utils.c`) is the private `data_to_hex`
//!   helper.
//! * `AVIO`/`av_log` are absent; the C code has no logging in these functions.
//!
//! # Rust model
//!
//! * The fixed C character arrays (`realm[200]`, `nonce[300]`, `qop[30]`,
//!   `opaque[300]`, `stale[10]`, `algorithm[sizeof("SHA-512-256-sess")]`,
//!   `constraints[8]`) are byte arrays with NUL termination, just like the C
//!   structs. Stale bytes past the terminator are left untouched when a
//!   shorter value is copied over a longer one, exactly like C's
//!   `ff_parse_key_value` callback writes.
//! * C's `av_malloc` failure paths become `Option` (`None`).
//! * `make_digest_auth` takes the two `av_get_random_seed()` words as a
//!   parameter so tests can reproduce a fixed cnonce. The public
//!   [`ff_http_auth_create_response`] draws them from
//!   `rustmpeg_util::av_get_random_seed()` exactly like C;
//!   [`make_digest_auth_with_cnonce_words`] exposes the same body with an
//!   explicit pair.
//! * Non-UTF-8 decoded credentials/headers are converted to `String` lossily
//!   at the C-string boundary; all ASCII/UTF-8 inputs are byte-exact.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::must_use_candidate,
    clippy::too_many_lines,
    clippy::similar_names
)]

use rustmpeg_util::avstring::{av_isspace, av_strcasecmp, av_stristart, av_strlcpy};
use rustmpeg_util::hash::{
    AV_HASH_MAX_SIZE, av_hash_alloc, av_hash_final, av_hash_get_size, av_hash_init, av_hash_update,
};
use rustmpeg_util::random_seed::av_get_random_seed;
use rustmpeg_util::{av_base64_encode, av_base64_size};

use crate::urldecode::ff_urldecode;

/// `HTTP_AUTH_NONE`.
pub const HTTP_AUTH_NONE: i32 = 0;
/// `HTTP_AUTH_BASIC`.
pub const HTTP_AUTH_BASIC: i32 = 1;
/// `HTTP_AUTH_DIGEST`.
pub const HTTP_AUTH_DIGEST: i32 = 2;

/// `sizeof(state->realm)`.
const REALM_SIZE: usize = 200;
/// `sizeof(digest->nonce)`.
const NONCE_SIZE: usize = 300;
/// `sizeof(digest->algorithm)` == `sizeof("SHA-512-256-sess")`.
const ALGORITHM_SIZE: usize = 17;
/// `sizeof(digest->qop)`.
const QOP_SIZE: usize = 30;
/// `sizeof(digest->opaque)`.
const OPAQUE_SIZE: usize = 300;
/// `sizeof(digest->stale)`.
const STALE_SIZE: usize = 10;

/// `typedef struct DigestParams` (httpauth.h).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DigestParams {
    /// Server specified nonce.
    pub nonce: [u8; NONCE_SIZE],
    /// Server specified digest algorithm.
    pub algorithm: [u8; ALGORITHM_SIZE],
    /// Quality of protection, containing the one that we've chosen to use,
    /// from the alternatives that the server offered.
    pub qop: [u8; QOP_SIZE],
    /// A server-specified string that should be included in authentication
    /// responses, not included in the actual digest calculation.
    pub opaque: [u8; OPAQUE_SIZE],
    /// The server indicated that the auth was ok, but needs to be redone with
    /// a new non-stale nonce.
    pub stale: [u8; STALE_SIZE],
    /// Nonce count, the number of earlier replies where this particular nonce
    /// has been used.
    pub nc: i32,
}

impl Default for DigestParams {
    fn default() -> Self {
        Self {
            nonce: [0; NONCE_SIZE],
            algorithm: [0; ALGORITHM_SIZE],
            qop: [0; QOP_SIZE],
            opaque: [0; OPAQUE_SIZE],
            stale: [0; STALE_SIZE],
            nc: 0,
        }
    }
}

/// `typedef struct HTTPAuthState` (httpauth.h). Must be zero-initialized
/// before use (`HTTPAuthState::default()`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HTTPAuthState {
    /// The currently chosen auth type.
    pub auth_type: i32,
    /// Authentication realm.
    pub realm: [u8; REALM_SIZE],
    /// The parameters specific to digest authentication.
    pub digest_params: DigestParams,
    /// Auth ok, but needs to be resent with a new nonce.
    pub stale: i32,
}

impl Default for HTTPAuthState {
    fn default() -> Self {
        Self {
            auth_type: HTTP_AUTH_NONE,
            realm: [0; REALM_SIZE],
            digest_params: DigestParams::default(),
            stale: 0,
        }
    }
}

impl HTTPAuthState {
    /// Visible realm string up to the first NUL (convenience accessor; the C
    /// field is the raw `realm` array).
    #[must_use]
    pub fn realm_str(&self) -> String {
        String::from_utf8_lossy(c_bytes(&self.realm)).into_owned()
    }
}

/// Visible bytes of a C string stored in a fixed-size array.
fn c_bytes(buf: &[u8]) -> &[u8] {
    let len = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    &buf[..len]
}

/// C `strncmp(key, literal, key_len) == 0`, where `key` is the raw key slice
/// returned by [`ff_parse_key_value`] (including the terminating `'='`).
/// Because the literal ends in `'='` and the key has no earlier `'='`, this is
/// effectively exact equality, but the prefix semantics of `strncmp` are kept
/// verbatim.
fn key_matches(key: &[u8], literal: &[u8]) -> bool {
    key.len() <= literal.len() && literal[..key.len()] == *key
}

/// Copy a value like the `ff_parse_key_value` callback does into a fixed
/// buffer: at most `dest.len() - 1` bytes, then NUL. Bytes after the NUL are
/// left untouched.
fn copy_c_str(dest: &mut [u8], src: &[u8]) {
    if dest.is_empty() {
        return;
    }
    let max = dest.len() - 1;
    let n = src.len().min(max);
    dest[..n].copy_from_slice(&src[..n]);
    dest[n] = 0;
}

/// One `key=value` pair produced by [`ff_parse_key_value`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KeyValue {
    /// Key bytes including the terminating `'='`, exactly the `(key, key_len)`
    /// pair passed to the C callback.
    pub key: Vec<u8>,
    /// Unescaped value bytes (quoted strings have `\"` and `\\` unescaped).
    pub value: Vec<u8>,
}

/// `ff_parse_key_value()` (libavformat/utils.c): parse comma/whitespace
/// separated `key=value` pairs. Quoted values are unquoted with backslash
/// escapes; unquoted values stop at whitespace or `,`.
pub fn ff_parse_key_value(s: &str) -> Vec<KeyValue> {
    let mut out = Vec::new();
    let all = s.as_bytes();
    let len = all.iter().position(|&b| b == 0).unwrap_or(all.len());
    let bytes = &all[..len];
    let mut pos = 0usize;

    loop {
        /* Skip whitespace and potential commas. */
        while pos < bytes.len() && (av_isspace(bytes[pos]) || bytes[pos] == b',') {
            pos += 1;
        }
        if pos >= bytes.len() {
            break;
        }

        let key_start = pos;
        let Some(eq_rel) = bytes[pos..].iter().position(|&b| b == b'=') else {
            break;
        };
        let eq = pos + eq_rel;
        pos = eq + 1;
        let key = bytes[key_start..pos].to_vec();

        let mut value = Vec::new();
        if pos < bytes.len() && bytes[pos] == b'"' {
            pos += 1;
            while pos < bytes.len() && bytes[pos] != b'"' {
                if bytes[pos] == b'\\' {
                    if pos + 1 >= bytes.len() {
                        break;
                    }
                    value.push(bytes[pos + 1]);
                    pos += 2;
                } else {
                    value.push(bytes[pos]);
                    pos += 1;
                }
            }
            if pos < bytes.len() && bytes[pos] == b'"' {
                pos += 1;
            }
        } else {
            while pos < bytes.len() && !(av_isspace(bytes[pos]) || bytes[pos] == b',') {
                value.push(bytes[pos]);
                pos += 1;
            }
        }

        out.push(KeyValue { key, value });
    }

    out
}

/// `ff_data_to_hex()` (libavformat/utils.c): lowercase hex into a string.
fn data_to_hex(src: &[u8], lowercase: bool) -> String {
    const HEX_UC: &[u8; 16] = b"0123456789ABCDEF";
    const HEX_LC: &[u8; 16] = b"0123456789abcdef";
    let table = if lowercase { HEX_LC } else { HEX_UC };
    let mut out = String::with_capacity(src.len() * 2);
    for &b in src {
        out.push(table[(b >> 4) as usize] as char);
        out.push(table[(b & 0xF) as usize] as char);
    }
    out
}

/// `handle_basic_params()`.
fn handle_basic_params(state: &mut HTTPAuthState, key: &[u8], value: &[u8]) {
    if key_matches(key, b"realm=") {
        copy_c_str(&mut state.realm, value);
    }
}

/// `handle_digest_params()`.
fn handle_digest_params(state: &mut HTTPAuthState, key: &[u8], value: &[u8]) {
    if key_matches(key, b"realm=") {
        copy_c_str(&mut state.realm, value);
    } else if key_matches(key, b"nonce=") {
        copy_c_str(&mut state.digest_params.nonce, value);
    } else if key_matches(key, b"opaque=") {
        copy_c_str(&mut state.digest_params.opaque, value);
    } else if key_matches(key, b"algorithm=") {
        copy_c_str(&mut state.digest_params.algorithm, value);
    } else if key_matches(key, b"qop=") {
        copy_c_str(&mut state.digest_params.qop, value);
    } else if key_matches(key, b"stale=") {
        copy_c_str(&mut state.digest_params.stale, value);
    }
}

/// `handle_digest_update()`.
fn handle_digest_update(state: &mut HTTPAuthState, key: &[u8], value: &[u8]) {
    if key_matches(key, b"nextnonce=") {
        copy_c_str(&mut state.digest_params.nonce, value);
    }
}

/// `choose_qop()`: keep "auth" if the server offered it as a standalone token
/// in the whitespace/comma separated list, else clear the qop string.
fn choose_qop(qop: &mut [u8]) {
    let visible = c_bytes(qop);
    let found = visible.windows(4).position(|w| w == b"auth");
    match found {
        Some(ptr) => {
            let end = ptr + 4;
            let before_ok =
                ptr == 0 || av_isspace(visible[ptr - 1]) || visible[ptr - 1] == b',';
            let after_ok =
                end >= visible.len() || av_isspace(visible[end]) || visible[end] == b',';
            if before_ok && after_ok {
                let _ = av_strlcpy(qop, b"auth");
            } else {
                qop[0] = 0;
            }
        }
        None => {
            qop[0] = 0;
        }
    }
}

/// `ff_http_auth_handle_header()`.
pub fn ff_http_auth_handle_header(state: &mut HTTPAuthState, key: &str, value: &str) {
    if av_strcasecmp(key, "WWW-Authenticate") == 0
        || av_strcasecmp(key, "Proxy-Authenticate") == 0
    {
        if av_stristart(value, "Basic ").is_some() && state.auth_type <= HTTP_AUTH_BASIC {
            state.auth_type = HTTP_AUTH_BASIC;
            state.realm[0] = 0;
            state.stale = 0;
            for kv in ff_parse_key_value(&value[6..]) {
                handle_basic_params(state, &kv.key, &kv.value);
            }
        } else if av_stristart(value, "Digest ").is_some() && state.auth_type <= HTTP_AUTH_DIGEST {
            state.auth_type = HTTP_AUTH_DIGEST;
            state.digest_params = DigestParams::default();
            state.realm[0] = 0;
            state.stale = 0;
            for kv in ff_parse_key_value(&value[7..]) {
                handle_digest_params(state, &kv.key, &kv.value);
            }
            choose_qop(&mut state.digest_params.qop);
            if av_strcasecmp_bytes(c_bytes(&state.digest_params.stale), b"true") {
                state.stale = 1;
            }
        }
    } else if av_strcasecmp(key, "Authentication-Info") == 0 {
        for kv in ff_parse_key_value(value) {
            handle_digest_update(state, &kv.key, &kv.value);
        }
    }
}

/// C `!av_strcasecmp(a, b)` for a byte slice and an ASCII literal.
fn av_strcasecmp_bytes(a: &[u8], b: &[u8]) -> bool {
    let mut i = 0usize;
    loop {
        let c1 = a.get(i).copied().unwrap_or(0).to_ascii_lowercase();
        let c2 = b.get(i).copied().unwrap_or(0).to_ascii_lowercase();
        if c1 != c2 {
            return false;
        }
        if c1 == 0 {
            return true;
        }
        i += 1;
    }
}

/// Hash a concatenation of byte strings with the requested algorithm,
/// returning the lowercase hex digest.
fn hash_strings(algorithm: &str, parts: &[&[u8]]) -> Option<String> {
    let mut hashctx = av_hash_alloc(algorithm).ok()?;
    let hash_size = av_hash_get_size(&hashctx) as usize;
    let mut hash = [0u8; AV_HASH_MAX_SIZE];
    av_hash_init(&mut hashctx);
    for part in parts {
        av_hash_update(&mut hashctx, part);
    }
    av_hash_final(&mut hashctx, &mut hash);
    Some(data_to_hex(&hash[..hash_size], true))
}

/// `make_digest_auth()` with explicit cnonce seed words (the two
/// `av_get_random_seed()` results). Returns `None` on unsupported algorithm or
/// qop.
pub fn make_digest_auth_with_cnonce_words(
    state: &mut HTTPAuthState,
    username: &str,
    password: &str,
    uri: &str,
    method: &str,
    cnonce_buf: [u32; 2],
) -> Option<String> {
    let digest = &mut state.digest_params;

    digest.nc = digest.nc.wrapping_add(1);
    let nc = format!("{:08x}", digest.nc as u32);

    let alg = c_bytes(&digest.algorithm);
    let (algorithm, is_session): (&str, bool) = if alg.is_empty() || alg == b"MD5" {
        ("MD5", false)
    } else if alg == b"MD5-sess" {
        ("MD5", true)
    } else if alg == b"SHA-256" {
        ("SHA256", false)
    } else if alg == b"SHA-256-sess" {
        ("SHA256", true)
    } else if alg == b"SHA-512-256" {
        ("SHA512/256", false)
    } else if alg == b"SHA-512-256-sess" {
        ("SHA512/256", true)
    } else {
        /* Unsupported algorithm */
        return None;
    };

    /* Generate a client nonce. */
    let mut cnonce_bytes = [0u8; 8];
    cnonce_bytes[..4].copy_from_slice(&cnonce_buf[0].to_ne_bytes());
    cnonce_bytes[4..].copy_from_slice(&cnonce_buf[1].to_ne_bytes());
    let cnonce = data_to_hex(&cnonce_bytes, true);

    let realm = c_bytes(&state.realm);

    let mut a1hash = hash_strings(
        algorithm,
        &[username.as_bytes(), b":", realm, b":", password.as_bytes()],
    )?;

    if is_session {
        a1hash = hash_strings(
            algorithm,
            &[
                a1hash.as_bytes(),
                b":",
                c_bytes(&digest.nonce),
                b":",
                cnonce.as_bytes(),
            ],
        )?;
    }

    let a2hash = hash_strings(algorithm, &[method.as_bytes(), b":", uri.as_bytes()])?;

    let qop_bytes = c_bytes(&digest.qop);
    let use_qop = qop_bytes == b"auth" || qop_bytes == b"auth-int";
    let response = if use_qop {
        hash_strings(
            algorithm,
            &[
                a1hash.as_bytes(),
                b":",
                c_bytes(&digest.nonce),
                b":",
                nc.as_bytes(),
                b":",
                cnonce.as_bytes(),
                b":",
                qop_bytes,
                b":",
                a2hash.as_bytes(),
            ],
        )?
    } else {
        hash_strings(
            algorithm,
            &[
                a1hash.as_bytes(),
                b":",
                c_bytes(&digest.nonce),
                b":",
                a2hash.as_bytes(),
            ],
        )?
    };

    if qop_bytes.is_empty() || qop_bytes == b"auth" {
    } else if qop_bytes == b"auth-int" {
        /* qop=auth-int not supported */
        return None;
    } else {
        /* Unsupported qop value. */
        return None;
    }

    let mut authstr = String::from("Authorization: Digest ");
    // TODO: Escape the quoted strings properly (matches upstream).
    authstr.push_str(&format!("username=\"{username}\""));
    authstr.push_str(&format!(
        ", realm=\"{}\"",
        String::from_utf8_lossy(realm)
    ));
    authstr.push_str(&format!(
        ", nonce=\"{}\"",
        String::from_utf8_lossy(c_bytes(&digest.nonce))
    ));
    authstr.push_str(&format!(", uri=\"{uri}\""));
    authstr.push_str(&format!(", response=\"{response}\""));

    if algorithm != "" && !c_bytes(&digest.algorithm).is_empty() {
        authstr.push_str(&format!(
            ", algorithm=\"{}\"",
            String::from_utf8_lossy(c_bytes(&digest.algorithm))
        ));
    }

    if !c_bytes(&digest.opaque).is_empty() {
        authstr.push_str(&format!(
            ", opaque=\"{}\"",
            String::from_utf8_lossy(c_bytes(&digest.opaque))
        ));
    }
    if !qop_bytes.is_empty() {
        authstr.push_str(&format!(
            ", qop=\"{}\", cnonce=\"{cnonce}\", nc={nc}",
            String::from_utf8_lossy(qop_bytes)
        ));
    }

    authstr.push_str("\r\n");
    Some(authstr)
}

/// `make_digest_auth()`: draws the two cnonce seed words from
/// `av_get_random_seed()` exactly like upstream.
pub fn make_digest_auth(
    state: &mut HTTPAuthState,
    username: &str,
    password: &str,
    uri: &str,
    method: &str,
) -> Option<String> {
    let cnonce_buf = [av_get_random_seed(), av_get_random_seed()];
    make_digest_auth_with_cnonce_words(
        state,
        username,
        password,
        uri,
        method,
        cnonce_buf,
    )
}

/// `ff_http_auth_create_response()`: build an `Authorization` header value
/// (terminated by `\r\n`) for the current authentication state.
pub fn ff_http_auth_create_response(
    state: &mut HTTPAuthState,
    auth: Option<&str>,
    path: &str,
    method: &str,
) -> Option<String> {
    /* Clear the stale flag, we assume the auth is ok now. It is reset
     * by the server headers if there's a new issue. */
    state.stale = 0;
    let auth = auth?;
    if !auth.contains(':') {
        return None;
    }

    if state.auth_type == HTTP_AUTH_BASIC {
        let decoded_auth = ff_urldecode(Some(auth), 0)?;
        let decoded_len = c_bytes(&decoded_auth).len();
        let auth_b64_len = av_base64_size(decoded_len);
        let mut b64 = vec![0u8; auth_b64_len];
        let encoded_len = av_base64_encode(&mut b64, &decoded_auth[..decoded_len])
            .unwrap_or(0);
        let mut out = String::from("Authorization: Basic ");
        out.push_str(&String::from_utf8_lossy(&b64[..encoded_len]));
        out.push_str("\r\n");
        Some(out)
    } else if state.auth_type == HTTP_AUTH_DIGEST {
        let decoded = ff_urldecode(Some(auth), 0)?;
        let visible = c_bytes(&decoded);
        let colon = visible.iter().position(|&b| b == b':');
        match colon {
            Some(pos) if !visible.contains(&b'\r') && !visible.contains(&b'\n')
                && !path.as_bytes().contains(&b'\r')
                && !path.as_bytes().contains(&b'\n') =>
            {
                let username = String::from_utf8_lossy(&visible[..pos]).into_owned();
                let password = String::from_utf8_lossy(&visible[pos + 1..]).into_owned();
                make_digest_auth(state, &username, &password, path, method)
            }
            _ => None,
        }
    } else {
        None
    }
}
