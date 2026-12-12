#pragma once
inline constexpr const char* kMimirRustClient = R"MIMIR_RUST(//! Mímir synchronous native client. Loaded by `mimir --rust`; std-only, no Cargo download.
use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Write};
use std::ops::Index;
use std::os::fd::FromRawFd;
use std::os::unix::net::UnixStream;
use std::sync::Mutex;

pub type Result<T> = std::result::Result<T, Error>;
#[derive(Debug, Clone)]
pub struct Error(pub String);
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for Error {}
impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Self(e.to_string())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    Null,
    Bool(bool),
    Number(String),
    String(String),
    Array(Vec<Value>),
    Object(BTreeMap<String, Value>),
    /// A Lua string whose contents are not necessarily UTF-8.
    Bytes(Vec<u8>),
    /// A non-finite Lua number or signed zero. Other numbers retain their JSON lexeme.
    Float(f64),
    /// A Lua table with sparse, mixed, or non-string keys.
    Table(Vec<(Value, Value)>),
}
impl Default for Value {
    fn default() -> Self {
        Self::Null
    }
}
impl Value {
    pub fn object(entries: &[(&str, Value)]) -> Self {
        Self::Object(
            entries
                .iter()
                .map(|(k, v)| (k.to_string(), v.clone()))
                .collect(),
        )
    }
    pub fn array(values: &[Value]) -> Self {
        Self::Array(values.to_vec())
    }
    pub fn bytes(values: &[u8]) -> Self {
        Self::Bytes(values.to_vec())
    }
    pub fn table(entries: &[(Value, Value)]) -> Self {
        Self::Table(entries.to_vec())
    }
    pub fn as_bytes(&self) -> Option<&[u8]> {
        match self {
            Self::Bytes(values) => Some(values),
            Self::String(value) => Some(value.as_bytes()),
            _ => None,
        }
    }
    pub fn as_table(&self) -> Option<&[(Value, Value)]> {
        if let Self::Table(entries) = self {
            Some(entries)
        } else {
            None
        }
    }
    /// Look up an original Lua table key. Numeric array keys here start at one;
    /// ordinary Rust `value[index]` continues to use zero-based array indices.
    pub fn get_key(&self, key: &Value) -> Option<&Value> {
        match self {
            Self::Table(entries) => entries.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            Self::Object(entries) => key.as_str().and_then(|k| entries.get(k)),
            Self::Array(entries) => key
                .as_u64()
                .and_then(|k| k.checked_sub(1))
                .and_then(|k| usize::try_from(k).ok())
                .and_then(|k| entries.get(k)),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        if let Self::String(s) = self {
            Some(s)
        } else {
            None
        }
    }
    pub fn as_array(&self) -> Option<&[Value]> {
        if let Self::Array(v) = self {
            Some(v)
        } else {
            None
        }
    }
    pub fn as_object(&self) -> Option<&BTreeMap<String, Value>> {
        if let Self::Object(v) = self {
            Some(v)
        } else {
            None
        }
    }
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Number(v) => v.parse().ok(),
            Self::Float(v) => Some(*v),
            _ => None,
        }
    }
    pub fn as_i64(&self) -> Option<i64> {
        if let Self::Number(v) = self {
            v.parse().ok()
        } else {
            None
        }
    }
    pub fn as_u64(&self) -> Option<u64> {
        if let Self::Number(v) = self {
            v.parse().ok()
        } else {
            None
        }
    }
    pub fn as_bool(&self) -> Option<bool> {
        if let Self::Bool(v) = self {
            Some(*v)
        } else {
            None
        }
    }
    pub fn is_null(&self) -> bool {
        matches!(self, Self::Null)
    }
    pub fn parse(s: &str) -> Result<Self> {
        let mut p = Parser {
            data: s.as_bytes(),
            pos: 0,
            maximum_depth: 64,
        };
        let value = p.value(0)?;
        p.space();
        if p.pos != p.data.len() {
            return Err(Error("trailing JSON data".into()));
        }
        Ok(value)
    }
    pub fn stringify(&self) -> Result<String> {
        let mut out = String::new();
        self.encode(&mut out, 0, 64)?;
        Ok(out)
    }
    fn encode(&self, out: &mut String, depth: usize, maximum_depth: usize) -> Result<()> {
        if depth > maximum_depth {
            return Err(Error("Mimir value nesting limit exceeded".into()));
        }
        match self {
            Self::Null => out.push_str("null"),
            Self::Bool(v) => out.push_str(if *v { "true" } else { "false" }),
            Self::Number(v) => {
                let parsed = Value::parse(v)?;
                if !matches!(parsed, Self::Number(_)) {
                    return Err(Error("invalid number".into()));
                }
                out.push_str(v);
            }
            Self::String(s) => quote(s, out),
            Self::Array(v) => {
                out.push('[');
                for (i, x) in v.iter().enumerate() {
                    if i > 0 {
                        out.push(',')
                    }
                    x.encode(out, depth + 1, maximum_depth)?;
                }
                out.push(']');
            }
            Self::Object(v) => {
                out.push('{');
                for (i, (k, x)) in v.iter().enumerate() {
                    if i > 0 {
                        out.push(',')
                    }
                    quote(k, out);
                    out.push(':');
                    x.encode(out, depth + 1, maximum_depth)?;
                }
                out.push('}');
            }
            Self::Float(value) if value.is_finite() => out.push_str(&format!("{:?}", value)),
            Self::Bytes(_) | Self::Float(_) | Self::Table(_) => {
                return Err(Error("binary strings, non-finite numbers and mixed tables require a native bridge call".into()));
            }
        }
        Ok(())
    }
    /// Invoke a native closure returned by a builder. Errors are propagated immediately.
    pub fn call(&self, args: &[Value]) -> Result<Value> {
        collapse(self.results(args)?)
    }
    /// Preserve Lua's full return tuple, including nil/error and false/error.
    pub fn results(&self, args: &[Value]) -> Result<Vec<Value>> {
        with_client(|client| {
            if self["$mimir_session"] != client.initial["session"] {
                return Err(Error("foreign native function".into()));
            }
            let id = self["$mimir_function"]
                .as_i64()
                .ok_or_else(|| Error("value is not a native function".into()))?;
            client.invoke(id, args)
        })
    }
}
const NULL: Value = Value::Null;
impl Index<&str> for Value {
    type Output = Value;
    fn index(&self, key: &str) -> &Value {
        self.as_object().and_then(|v| v.get(key)).unwrap_or(&NULL)
    }
}
impl Index<usize> for Value {
    type Output = Value;
    fn index(&self, key: usize) -> &Value {
        self.as_array().and_then(|v| v.get(key)).unwrap_or(&NULL)
    }
}
impl From<&str> for Value {
    fn from(v: &str) -> Self {
        Self::String(v.into())
    }
}
impl From<String> for Value {
    fn from(v: String) -> Self {
        Self::String(v)
    }
}
impl From<bool> for Value {
    fn from(v: bool) -> Self {
        Self::Bool(v)
    }
}
macro_rules! integers {($($t:ty),*)=>{$(impl From<$t> for Value {fn from(v:$t)->Self {Self::Number(v.to_string())}})*}}
integers!(i8, i16, i32, i64, isize, u8, u16, u32, u64, usize);
impl From<f64> for Value {
    fn from(v: f64) -> Self {
        if v.is_finite() && !(v == 0.0 && v.is_sign_negative()) {
            Self::Number(format!("{:?}", v))
        } else {
            Self::Float(v)
        }
    }
}
impl From<f32> for Value {
    fn from(v: f32) -> Self {
        (v as f64).into()
    }
}
impl<T: Into<Value>> From<Vec<T>> for Value {
    fn from(v: Vec<T>) -> Self {
        Self::Array(v.into_iter().map(Into::into).collect())
    }
}
fn quote(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c < ' ' => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}
struct Parser<'a> {
    data: &'a [u8],
    pos: usize,
    maximum_depth: usize,
}
impl Parser<'_> {
    fn space(&mut self) {
        while self.pos < self.data.len()
            && matches!(self.data[self.pos], b' ' | b'\n' | b'\r' | b'\t')
        {
            self.pos += 1
        }
    }
    fn byte(&mut self) -> Result<u8> {
        let b = *self
            .data
            .get(self.pos)
            .ok_or_else(|| Error("truncated JSON".into()))?;
        self.pos += 1;
        Ok(b)
    }
    fn expect(&mut self, b: u8) -> Result<()> {
        if self.byte()? == b {
            Ok(())
        } else {
            Err(Error("invalid JSON delimiter".into()))
        }
    }
    fn hex(&mut self) -> Result<u32> {
        let mut n = 0;
        for _ in 0..4 {
            n = n * 16
                + (self.byte()? as char)
                    .to_digit(16)
                    .ok_or_else(|| Error("invalid unicode escape".into()))?;
        }
        Ok(n)
    }
    fn string(&mut self) -> Result<String> {
        self.expect(b'"')?;
        let mut out = Vec::new();
        loop {
            match self.byte()? {
                b'"' => return String::from_utf8(out).map_err(|e| Error(e.to_string())),
                b'\\' => match self.byte()? {
                    b'"' => out.push(b'"'),
                    b'\\' => out.push(b'\\'),
                    b'/' => out.push(b'/'),
                    b'b' => out.push(8),
                    b'f' => out.push(12),
                    b'n' => out.push(10),
                    b'r' => out.push(13),
                    b't' => out.push(9),
                    b'u' => {
                        let mut n = self.hex()?;
                        if (0xd800..=0xdbff).contains(&n) {
                            self.expect(b'\\')?;
                            self.expect(b'u')?;
                            let lo = self.hex()?;
                            if !(0xdc00..=0xdfff).contains(&lo) {
                                return Err(Error("invalid surrogate".into()));
                            }
                            n = 0x10000 + ((n - 0xd800) << 10) + (lo - 0xdc00);
                        }
                        let c = char::from_u32(n)
                            .ok_or_else(|| Error("invalid unicode scalar".into()))?;
                        out.extend_from_slice(c.encode_utf8(&mut [0; 4]).as_bytes());
                    }
                    _ => return Err(Error("invalid string escape".into())),
                },
                b if b < 32 => return Err(Error("control byte in JSON string".into())),
                b => out.push(b),
            }
        }
    }
    fn value(&mut self, depth: usize) -> Result<Value> {
        if depth > self.maximum_depth {
            return Err(Error("Mimir value nesting limit exceeded".into()));
        }
        self.space();
        match self.data.get(self.pos).copied() {
            Some(b'"') => Ok(Value::String(self.string()?)),
            Some(b'[') => {
                self.pos += 1;
                let mut v = Vec::new();
                self.space();
                if self.data.get(self.pos) == Some(&b']') {
                    self.pos += 1;
                    return Ok(Value::Array(v));
                }
                loop {
                    v.push(self.value(depth + 1)?);
                    self.space();
                    match self.byte()? {
                        b']' => break,
                        b',' => (),
                        _ => return Err(Error("invalid array".into())),
                    }
                }
                Ok(Value::Array(v))
            }
            Some(b'{') => {
                self.pos += 1;
                let mut v = BTreeMap::new();
                self.space();
                if self.data.get(self.pos) == Some(&b'}') {
                    self.pos += 1;
                    return Ok(Value::Object(v));
                }
                loop {
                    self.space();
                    let key = self.string()?;
                    self.space();
                    self.expect(b':')?;
                    v.insert(key, self.value(depth + 1)?);
                    self.space();
                    match self.byte()? {
                        b'}' => break,
                        b',' => (),
                        _ => return Err(Error("invalid object".into())),
                    }
                }
                Ok(Value::Object(v))
            }
            Some(b'n' | b't' | b'f') => {
                for (word, v) in [
                    ("null", Value::Null),
                    ("true", Value::Bool(true)),
                    ("false", Value::Bool(false)),
                ] {
                    if self.data[self.pos..].starts_with(word.as_bytes()) {
                        self.pos += word.len();
                        return Ok(v);
                    }
                }
                Err(Error("invalid literal".into()))
            }
            Some(b'-' | b'0'..=b'9') => {
                let start = self.pos;
                if self.data[self.pos] == b'-' {
                    self.pos += 1
                }
                match self.byte()? {
                    b'0' => (),
                    b'1'..=b'9' => {
                        while matches!(self.data.get(self.pos), Some(b'0'..=b'9')) {
                            self.pos += 1
                        }
                    }
                    _ => return Err(Error("invalid number".into())),
                }
                for marker in [b'.', b'e'] {
                    let next = self.data.get(self.pos).copied();
                    if next == Some(marker) || (marker == b'e' && next == Some(b'E')) {
                        self.pos += 1;
                        if marker == b'e' && matches!(self.data.get(self.pos), Some(b'+' | b'-')) {
                            self.pos += 1
                        }
                        let digits = self.pos;
                        while matches!(self.data.get(self.pos), Some(b'0'..=b'9')) {
                            self.pos += 1
                        }
                        if digits == self.pos {
                            return Err(Error("invalid number".into()));
                        }
                    }
                }
                let s = std::str::from_utf8(&self.data[start..self.pos]).unwrap();
                let n = s.parse::<f64>().map_err(|e| Error(e.to_string()))?;
                if !n.is_finite() {
                    return Err(Error("non-finite number".into()));
                }
                Ok(Value::Number(s.into()))
            }
            _ => Err(Error("invalid JSON value".into())),
        }
    }
}
struct Client {
    input: BufReader<UnixStream>,
    output: UnixStream,
    initial: Value,
}

fn tagged(session: &str, name: &str, value: Value) -> Value {
    Value::object(&[("$mimir_session", session.into()), (name, value)])
}

// Special Lua values are represented only on the private, session-scoped wire.
// Plain JSON objects that happen to contain a reserved name remain user data.
fn to_wire(value: &Value, session: &str, depth: usize) -> Result<Value> {
    if depth > 64 {
        return Err(Error("Mimir value nesting exceeds 64".into()));
    }
    Ok(match value {
        Value::Bytes(bytes) => tagged(session, "$mimir_bytes", bytes.clone().into()),
        Value::Float(value) => {
            let name = if value.is_nan() {
                "nan"
            } else if *value == f64::INFINITY {
                "inf"
            } else if *value == f64::NEG_INFINITY {
                "-inf"
            } else if *value == 0.0 && value.is_sign_negative() {
                "-0"
            } else {
                return Ok((*value).into());
            };
            tagged(session, "$mimir_float", name.into())
        }
        Value::Table(entries) => {
            let values = entries
                .iter()
                .map(|(key, value)| {
                    Ok(Value::Array(vec![
                        to_wire(key, session, depth + 1)?,
                        to_wire(value, session, depth + 1)?,
                    ]))
                })
                .collect::<Result<Vec<_>>>()?;
            tagged(session, "$mimir_table", Value::Array(values))
        }
        Value::Array(values) => Value::Array(
            values
                .iter()
                .map(|v| to_wire(v, session, depth + 1))
                .collect::<Result<_>>()?,
        ),
        Value::Object(values) => Value::Object(
            values
                .iter()
                .map(|(k, v)| Ok((k.clone(), to_wire(v, session, depth + 1)?)))
                .collect::<Result<_>>()?,
        ),
        _ => value.clone(),
    })
}

fn from_wire(value: Value, session: &str, depth: usize) -> Result<Value> {
    if depth > 64 {
        return Err(Error("Mimir value nesting exceeds 64".into()));
    }
    match value {
        Value::Object(mut object) => {
            if object.get("$mimir_session").and_then(Value::as_str) == Some(session) {
                if let Some(value) = object.remove("$mimir_integer") {
                    let value = value
                        .as_str()
                        .ok_or_else(|| Error("invalid native integer".into()))?;
                    let parsed = value
                        .parse::<i64>()
                        .map_err(|_| Error("native integer exceeds signed 64-bit range".into()))?;
                    if parsed.to_string() != value {
                        return Err(Error("invalid native integer spelling".into()));
                    }
                    return Ok(parsed.into());
                }
                if let Some(value) = object.remove("$mimir_bytes") {
                    let values = value
                        .as_array()
                        .ok_or_else(|| Error("invalid native binary string".into()))?;
                    let bytes = values
                        .iter()
                        .map(|v| {
                            v.as_u64()
                                .and_then(|n| u8::try_from(n).ok())
                                .ok_or_else(|| Error("invalid native binary string".into()))
                        })
                        .collect::<Result<Vec<_>>>()?;
                    return Ok(Value::Bytes(bytes));
                }
                if let Some(value) = object.remove("$mimir_float") {
                    return match value.as_str() {
                        Some("nan") => Ok(Value::Float(f64::NAN)),
                        Some("inf") => Ok(Value::Float(f64::INFINITY)),
                        Some("-inf") => Ok(Value::Float(f64::NEG_INFINITY)),
                        Some("-0") => Ok(Value::Float(-0.0)),
                        _ => Err(Error("invalid native floating point value".into())),
                    };
                }
                if let Some(value) = object.remove("$mimir_table") {
                    let values = value
                        .as_array()
                        .ok_or_else(|| Error("invalid native mixed table".into()))?;
                    let mut entries = Vec::with_capacity(values.len());
                    for pair in values {
                        let pair = pair
                            .as_array()
                            .ok_or_else(|| Error("invalid native table entry".into()))?;
                        if pair.len() != 2 {
                            return Err(Error("invalid native table entry".into()));
                        }
                        entries.push((
                            from_wire(pair[0].clone(), session, depth + 1)?,
                            from_wire(pair[1].clone(), session, depth + 1)?,
                        ));
                    }
                    return Ok(Value::Table(entries));
                }
            }
            Ok(Value::Object(
                object
                    .into_iter()
                    .map(|(k, v)| Ok((k, from_wire(v, session, depth + 1)?)))
                    .collect::<Result<_>>()?,
            ))
        }
        Value::Array(values) => Ok(Value::Array(
            values
                .into_iter()
                .map(|v| from_wire(v, session, depth + 1))
                .collect::<Result<_>>()?,
        )),
        _ => Ok(value),
    }
}

impl Client {
    fn receive(input: &mut BufReader<UnixStream>) -> Result<Value> {
        let mut s = String::new();
        if input.read_line(&mut s)? == 0 {
            return Err(Error("Mimir native bridge disconnected".into()));
        }
        // A logical Lua mixed table uses three JSON containers on the wire.
        // Keep the logical value limit at 64 while allowing that envelope.
        let mut parser = Parser {
            data: s.as_bytes(),
            pos: 0,
            maximum_depth: 256,
        };
        let value = parser.value(0)?;
        parser.space();
        if parser.pos != parser.data.len() {
            return Err(Error("trailing native JSON data".into()));
        }
        Ok(value)
    }
    fn connect() -> Result<Self> {
        // Descriptor 3 is supplied exclusively by the Mimir process.
        if std::env::var_os("MIMIR_NATIVE_BRIDGE").is_none() {
            return Err(Error("run this client with mimir --rust".into()));
        }
        let output = unsafe { UnixStream::from_raw_fd(3) };
        let mut input = BufReader::new(output.try_clone()?);
        let initial = Self::receive(&mut input)?;
        let session = initial["session"]
            .as_str()
            .ok_or_else(|| Error("invalid native session".into()))?
            .to_string();
        let initial = from_wire(initial, &session, 0)?;
        Ok(Self {
            input,
            output,
            initial,
        })
    }
    fn invoke(&mut self, id: i64, args: &[Value]) -> Result<Vec<Value>> {
        let session = self.initial["session"]
            .as_str()
            .ok_or_else(|| Error("invalid native session".into()))?;
        let args = args
            .iter()
            .map(|v| to_wire(v, session, 0))
            .collect::<Result<Vec<_>>>()?;
        let mut request = String::new();
        Value::object(&[("function", id.into()), ("args", Value::Array(args))]).encode(
            &mut request,
            0,
            256,
        )?;
        self.output.write_all(request.as_bytes())?;
        self.output.write_all(b"\n")?;
        let response = from_wire(Self::receive(&mut self.input)?, session, 0)?;
        if let Some(error) = response["error"].as_str() {
            return Err(Error(error.into()));
        }
        response["results"]
            .as_array()
            .map(|v| v.to_vec())
            .ok_or_else(|| Error("invalid native reply".into()))
    }
}
// One channel owner per process; serialize request/reply pairs across Rust threads.
static CLIENT: Mutex<Option<Client>> = Mutex::new(None);
fn with_client<T>(operation: impl FnOnce(&mut Client) -> Result<T>) -> Result<T> {
    let mut slot = CLIENT
        .lock()
        .map_err(|_| Error("native bridge lock poisoned".into()))?;
    operation(client(&mut slot)?)
}
fn client(slot: &mut Option<Client>) -> Result<&mut Client> {
    if slot.is_none() {
        *slot = Some(Client::connect()?)
    }
    Ok(slot.as_mut().unwrap())
}
fn collapse(mut values: Vec<Value>) -> Result<Value> {
    if values.len() >= 2 && (values[0].is_null() || values[0] == Value::Bool(false)) {
        if let Some(s) = values[1].as_str() {
            return Err(Error(s.into()));
        }
    }
    Ok(match values.len() {
        0 => Value::Null,
        1 => values.remove(0),
        _ => Value::Array(values),
    })
}
/// Complete namespace snapshot, including arg, CONF, CONF_PATH, CONF_DIR and ROOTWORK.
pub fn globals() -> Result<Value> {
    with_client(|client| Ok(client.initial["globals"].clone()))
}
/// Call any reference API by dotted name, without a duplicated function catalogue.
pub fn call(path: &str, args: &[Value]) -> Result<Value> {
    collapse(results(path, args)?)
}
pub fn results(path: &str, args: &[Value]) -> Result<Vec<Value>> {
    with_client(|client| {
        // Resolve in place: ordinary calls must not copy the whole API manifest.
        let globals = &client.initial["globals"];
        let name = path.strip_prefix("Mimir.").unwrap_or(path);
        let canonical;
        let name = if let Some((module, suffix)) = name.split_once('.') {
            let alias = match module {
                "architectures" => Some("Architectures"),
                "tokenizer" => Some("Tokenizer"),
                "dataset" => Some("Dataset"),
                "htop" => Some("Htop"),
                "viz" => Some("Viz"),
                _ => None,
            };
            if let Some(module) = alias {
                canonical = format!("{}.{}", module, suffix);
                &canonical
            } else {
                name
            }
        } else {
            name
        };
        let mut value = if globals["Mimir"][name.split('.').next().unwrap_or("")].is_null() {
            globals
        } else {
            &globals["Mimir"]
        };
        for part in name.split('.') {
            value = &value[part];
        }
        if value["$mimir_session"] != client.initial["session"] {
            return Err(Error("unknown native function".into()));
        }
        let id = value["$mimir_function"]
            .as_i64()
            .ok_or_else(|| Error("value is not a native function".into()))?;
        client.invoke(id, args)
    })
}
/// Preserve float type for integral-valued float buffers, as in Lua's number arrays.
pub fn floats(values: &[f32]) -> Result<Value> {
    let session = with_client(|client| Ok::<_, Error>(client.initial["session"].clone()))?;
    Ok(Value::object(&[
        ("$mimir_session", session),
        ("$mimir_array_kind", "float".into()),
        ("data", values.to_vec().into()),
    ]))
}
pub fn arg() -> Result<Value> {
    with_client(|client| Ok(client.initial["globals"]["arg"].clone()))
}
pub fn conf() -> Result<Value> {
    with_client(|client| Ok(client.initial["globals"]["CONF"].clone()))
}
pub fn conf_path() -> Result<Value> {
    with_client(|client| Ok(client.initial["globals"]["CONF_PATH"].clone()))
}
pub fn conf_dir() -> Result<Value> {
    with_client(|client| Ok(client.initial["globals"]["CONF_DIR"].clone()))
}
pub fn root_work() -> Result<Value> {
    with_client(|client| Ok(client.initial["globals"]["ROOTWORK"].clone()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lossless_native_values_and_reserved_user_keys() -> Result<()> {
        let session = "rust-unit-session";
        let bytes = Value::bytes(&[0, 0xff, 0x80, b'A']);
        assert_eq!(from_wire(to_wire(&bytes, session, 0)?, session, 0)?, bytes);
        assert_eq!(bytes.as_bytes(), Some(&[0, 0xff, 0x80, b'A'][..]));
        assert!(bytes.stringify().is_err());

        for value in [i64::MIN, i64::MAX, 9_007_199_254_740_993_i64] {
            let wire = tagged(session, "$mimir_integer", value.to_string().into());
            assert_eq!(from_wire(wire, session, 0)?.as_i64(), Some(value));
        }
        for spelling in ["+1", "01", "9223372036854775808"] {
            assert!(from_wire(
                tagged(session, "$mimir_integer", spelling.into()),
                session,
                0
            )
            .is_err());
        }
        let table = Value::table(&[
            ((-3).into(), bytes.clone()),
            (false.into(), f64::NAN.into()),
            ("named".into(), Value::Array(vec![])),
        ]);
        let restored = from_wire(to_wire(&table, session, 0)?, session, 0)?;
        assert_eq!(restored.get_key(&(-3).into()), Some(&bytes));
        assert!(restored
            .get_key(&false.into())
            .and_then(Value::as_f64)
            .unwrap()
            .is_nan());
        assert_eq!(restored.as_table().unwrap().len(), 3);
        for value in [f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(
                from_wire(to_wire(&value.into(), session, 0)?, session, 0)?.as_f64(),
                Some(value)
            );
        }
        let negative_zero = from_wire(to_wire(&Value::from(-0.0), session, 0)?, session, 0)?;
        assert_eq!(
            negative_zero.as_f64().unwrap().to_bits(),
            (-0.0_f64).to_bits()
        );
        assert_eq!(
            to_wire(&Value::from(-0.0), session, 0)?,
            tagged(session, "$mimir_float", "-0".into())
        );
        assert_eq!(Value::from(-0.0).stringify()?, "-0.0");
        let marker = Value::object(&[("$mimir_bytes", vec![255_u8].into())]);
        assert_eq!(from_wire(marker.clone(), session, 0)?, marker);
        let foreign = tagged("foreign-session", "$mimir_float", "nan".into());
        assert_eq!(from_wire(foreign.clone(), session, 0)?, foreign);
        assert!(from_wire(
            tagged(session, "$mimir_bytes", "invalid".into()),
            session,
            0
        )
        .is_err());
        assert!(from_wire(
            tagged(session, "$mimir_bytes", vec![256].into()),
            session,
            0
        )
        .is_err());
        assert!(from_wire(tagged(session, "$mimir_table", vec![1].into()), session, 0).is_err());
        Ok(())
    }

    #[test]
    fn deep_mixed_tables_keep_logical_depth_limit() -> Result<()> {
        let mut value = Value::Null;
        for _ in 0..50 {
            value = Value::table(&[("key".into(), value)]);
        }
        let wire = to_wire(&value, "depth", 0)?;
        let mut encoded = String::new();
        wire.encode(&mut encoded, 0, 256)?;
        let mut parser = Parser {
            data: encoded.as_bytes(),
            pos: 0,
            maximum_depth: 256,
        };
        assert_eq!(from_wire(parser.value(0)?, "depth", 0)?, value);
        Ok(())
    }

    #[test]
    fn socket_client_preserves_raw_results_and_special_arguments() -> Result<()> {
        let (output, mut server) = UnixStream::pair()?;
        let input = BufReader::new(output.try_clone()?);
        let mut client = Client {
            input,
            output,
            initial: Value::object(&[("session", "socket-test".into())]),
        };
        let worker = std::thread::spawn(move || -> Result<()> {
            let request = Client::receive(&mut BufReader::new(server.try_clone()?))?;
            assert_eq!(request["function"].as_i64(), Some(42));
            assert_eq!(
                request["args"][0]["$mimir_session"].as_str(),
                Some("socket-test")
            );
            assert_eq!(request["args"][0]["$mimir_bytes"][1].as_u64(), Some(255));
            assert_eq!(request["args"][1]["$mimir_function"].as_i64(), Some(7));
            let response = Value::object(&[(
                "results",
                Value::Array(vec![Value::Null, "native failure".into(), Value::Null]),
            )])
            .stringify()?;
            server.write_all(response.as_bytes())?;
            server.write_all(b"\n")?;
            Ok(())
        });
        let function = Value::object(&[
            ("$mimir_function", 7.into()),
            ("$mimir_session", "socket-test".into()),
        ]);
        let values = client.invoke(42, &[Value::bytes(&[0, 255]), function])?;
        assert_eq!(
            values,
            vec![Value::Null, "native failure".into(), Value::Null]
        );
        assert!(collapse(values).is_err());
        worker
            .join()
            .map_err(|_| Error("socket worker failed".into()))??;
        Ok(())
    }
}


)MIMIR_RUST";
