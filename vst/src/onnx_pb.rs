//! Minimal zero-dependency ONNX Protobuf wire reader for float32 initializers and Constant nodes.
//!
//! Reads `ModelProto.graph` (field 7) -> `GraphProto.initializer` (field 5) and
//! `GraphProto.node` (field 1, `op_type == "Constant"`, `attribute[name == "value"].t`).

use std::collections::HashMap;
use std::fs;
use std::path::Path;

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn eof(&self) -> bool {
        self.pos >= self.buf.len()
    }

    fn read_varint(&mut self) -> Result<u64, String> {
        let mut out = 0u64;
        let mut shift = 0u32;
        while self.pos < self.buf.len() {
            let b = self.buf[self.pos];
            self.pos += 1;
            out |= u64::from(b & 0x7f) << shift;
            if (b & 0x80) == 0 {
                return Ok(out);
            }
            shift += 7;
            if shift >= 64 {
                return Err("Protobuf varint overflow".into());
            }
        }
        Err("Unexpected EOF reading varint".into())
    }

    fn read_bytes(&mut self) -> Result<&'a [u8], String> {
        let len = self.read_varint()? as usize;
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| "Protobuf length overflow".to_string())?;
        if end > self.buf.len() {
            return Err("Unexpected EOF reading length-delimited field".into());
        }
        let slice = &self.buf[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_f32(&mut self) -> Result<f32, String> {
        if self.pos + 4 > self.buf.len() {
            return Err("Unexpected EOF reading fixed32".into());
        }
        let v = f32::from_le_bytes([
            self.buf[self.pos],
            self.buf[self.pos + 1],
            self.buf[self.pos + 2],
            self.buf[self.pos + 3],
        ]);
        self.pos += 4;
        Ok(v)
    }

    fn skip_field(&mut self, wire_type: u64) -> Result<(), String> {
        match wire_type {
            0 => {
                let _ = self.read_varint()?;
                Ok(())
            }
            1 => {
                if self.pos + 8 > self.buf.len() {
                    return Err("Unexpected EOF skipping fixed64".into());
                }
                self.pos += 8;
                Ok(())
            }
            2 => {
                let _ = self.read_bytes()?;
                Ok(())
            }
            5 => {
                if self.pos + 4 > self.buf.len() {
                    return Err("Unexpected EOF skipping fixed32".into());
                }
                self.pos += 4;
                Ok(())
            }
            other => Err(format!("Unsupported protobuf wire type {other}")),
        }
    }
}

fn parse_tensor_f32(buf: &[u8]) -> Result<(String, Vec<f32>), String> {
    let mut r = Reader::new(buf);
    let mut name = String::new();
    let mut data_type = 0u64;
    let mut float_data = Vec::new();
    let mut raw_data: Option<&[u8]> = None;

    while !r.eof() {
        let tag = r.read_varint()?;
        let field = tag >> 3;
        let wire = tag & 7;
        match (field, wire) {
            (2, 0) => data_type = r.read_varint()?,
            (4, 2) => {
                let bytes = r.read_bytes()?;
                if !bytes.len().is_multiple_of(4) {
                    return Err("Packed float_data byte len not divisible by 4".into());
                }
                float_data.reserve(bytes.len() / 4);
                for ch in bytes.chunks_exact(4) {
                    float_data.push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
                }
            }
            (4, 5) => float_data.push(r.read_f32()?),
            (8, 2) => {
                let s = r.read_bytes()?;
                name = String::from_utf8_lossy(s).into_owned();
            }
            (9, 2) => raw_data = Some(r.read_bytes()?),
            _ => r.skip_field(wire)?,
        }
    }

    // ONNX TensorProto::DataType::FLOAT == 1 (or omitted if float_data populated)
    if !float_data.is_empty() {
        return Ok((name, float_data));
    }
    if data_type == 1
        && let Some(raw) = raw_data
        && !raw.is_empty()
    {
        if !raw.len().is_multiple_of(4) {
            return Err(format!(
                "ONNX raw_data byte len {} not divisible by 4",
                raw.len()
            ));
        }
        let mut out = Vec::with_capacity(raw.len() / 4);
        for ch in raw.chunks_exact(4) {
            out.push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
        }
        return Ok((name, out));
    }
    Ok((name, Vec::new()))
}

fn parse_attr_value_tensor(buf: &[u8]) -> Result<Option<Vec<f32>>, String> {
    let mut r = Reader::new(buf);
    let mut is_value = false;
    let mut tensor_bytes: Option<&[u8]> = None;

    while !r.eof() {
        let tag = r.read_varint()?;
        let field = tag >> 3;
        let wire = tag & 7;
        match (field, wire) {
            (1, 2) => is_value = r.read_bytes()? == b"value",
            (5, 2) => tensor_bytes = Some(r.read_bytes()?),
            _ => r.skip_field(wire)?,
        }
    }

    if is_value && let Some(tb) = tensor_bytes {
        let (_, vals) = parse_tensor_f32(tb)?;
        if !vals.is_empty() {
            return Ok(Some(vals));
        }
    }
    Ok(None)
}

fn parse_constant_node(buf: &[u8]) -> Result<Option<(String, Vec<f32>)>, String> {
    let mut r = Reader::new(buf);
    let mut first_output: Option<String> = None;
    let mut is_constant = false;
    let mut attrs: Vec<&[u8]> = Vec::new();

    while !r.eof() {
        let tag = r.read_varint()?;
        let field = tag >> 3;
        let wire = tag & 7;
        match (field, wire) {
            (2, 2) => {
                let s = r.read_bytes()?;
                if first_output.is_none() {
                    first_output = Some(String::from_utf8_lossy(s).into_owned());
                }
            }
            (4, 2) => is_constant = r.read_bytes()? == b"Constant",
            (5, 2) => attrs.push(r.read_bytes()?),
            _ => r.skip_field(wire)?,
        }
    }

    if is_constant && let Some(out_name) = first_output {
        for ab in attrs {
            if let Some(vals) = parse_attr_value_tensor(ab)? {
                return Ok(Some((out_name, vals)));
            }
        }
    }
    Ok(None)
}

fn parse_graph(buf: &[u8], map: &mut HashMap<String, Vec<f32>>) -> Result<(), String> {
    let mut r = Reader::new(buf);
    while !r.eof() {
        let tag = r.read_varint()?;
        let field = tag >> 3;
        let wire = tag & 7;
        match (field, wire) {
            (1, 2) => {
                if let Some((out_name, vals)) = parse_constant_node(r.read_bytes()?)? {
                    map.insert(out_name, vals);
                }
            }
            (5, 2) => {
                let (name, vals) = parse_tensor_f32(r.read_bytes()?)?;
                if !name.is_empty() && !vals.is_empty() {
                    map.insert(name, vals);
                }
            }
            _ => r.skip_field(wire)?,
        }
    }
    Ok(())
}

/// Load all float32 initializers and `Constant` node tensor values from an ONNX file.
pub fn load_onnx_f32_map(path: &Path) -> Result<HashMap<String, Vec<f32>>, String> {
    let bytes = fs::read(path).map_err(|e| format!("Read {}: {e}", path.display()))?;
    let mut r = Reader::new(&bytes);
    let mut map = HashMap::new();
    let mut saw_graph = false;

    while !r.eof() {
        let tag = r.read_varint()?;
        let field = tag >> 3;
        let wire = tag & 7;
        match (field, wire) {
            (7, 2) => {
                saw_graph = true;
                parse_graph(r.read_bytes()?, &mut map)?;
            }
            _ => r.skip_field(wire)?,
        }
    }
    if !saw_graph {
        return Err(format!("ONNX file {} missing GraphProto", path.display()));
    }
    Ok(map)
}

pub fn take_vec(
    map: &HashMap<String, Vec<f32>>,
    name: &str,
    expected: usize,
) -> Result<Vec<f32>, String> {
    let v = map
        .get(name)
        .ok_or_else(|| format!("Missing ONNX tensor '{name}'"))?;
    if v.len() != expected {
        return Err(format!(
            "ONNX tensor '{name}' len {} != expected {expected}",
            v.len()
        ));
    }
    Ok(v.clone())
}
