//! GRIB edition 2 files.
//!
//! Opening a file scans the message headers only: section offsets plus the
//! few fields needed to arrange messages into arrays (parameter, level type
//! and value, valid time, ensemble member, grid). Values are decoded on
//! demand, one message per chunk request, with a small cache so that the
//! several chunks cut from one large field share a single decode.
//!
//! The decoding of the packing schemes (simple, complex, CCSDS, JPEG2000,
//! PNG, run-length) is done by the pure-Rust `grib` crate.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::Path;
use std::sync::{Arc, OnceLock};

use chrono::{NaiveDate, TimeZone, Utc};
use grib::Grib2SubmessageDecoder;
use moka::sync::Cache;
use serde_json::{Map, Value, json};
use zarr_gateway_core::fill::float_to_json;
use zarr_gateway_core::{
    Array, ArraySource, Chunk, DType, Dataset, Encoding, Error, FillValue, Result,
};

use crate::file::{FileIdentity, SourceFile};
use crate::inline::InlineSource;

/// Elements per chunk along the spatial dimensions (8 MiB of float32).
pub const SPATIAL_CHUNK_ELEMS: u64 = 1 << 21;

/// Upper bound for decoded fields kept in memory.
const DECODE_CACHE_BYTES: u64 = 512 * 1024 * 1024;

type DecodeKey = (FileIdentity, u64);

fn decode_cache() -> &'static Cache<DecodeKey, Arc<Vec<f32>>> {
    static CACHE: OnceLock<Cache<DecodeKey, Arc<Vec<f32>>>> = OnceLock::new();
    CACHE.get_or_init(|| {
        Cache::builder()
            .max_capacity(DECODE_CACHE_BYTES)
            .weigher(|_k, v: &Arc<Vec<f32>>| (v.len() * 4).min(u32::MAX as usize) as u32)
            .time_to_idle(std::time::Duration::from_secs(120))
            .build()
    })
}

// ---------------------------------------------------------------------------
// Low-level helpers

fn be_u16(b: &[u8]) -> u16 {
    u16::from_be_bytes([b[0], b[1]])
}

fn be_u32(b: &[u8]) -> u32 {
    u32::from_be_bytes([b[0], b[1], b[2], b[3]])
}

/// GRIB2 signed integers use sign-and-magnitude, not two's complement.
fn sm32(b: &[u8]) -> i64 {
    let v = be_u32(b);
    let mag = (v & 0x7fff_ffff) as i64;
    if v & 0x8000_0000 != 0 { -mag } else { mag }
}

fn sm8(b: u8) -> i32 {
    let mag = (b & 0x7f) as i32;
    if b & 0x80 != 0 { -mag } else { mag }
}

fn need(section: &[u8], len: usize, what: &str) -> Result<()> {
    if section.len() < len {
        Err(Error::corrupt(format!(
            "GRIB {what} is too short ({} bytes)",
            section.len()
        )))
    } else {
        Ok(())
    }
}

fn datetime(b: &[u8]) -> Result<i64> {
    let (y, mo, d, h, mi, s) = (
        be_u16(b) as i32,
        b[2] as u32,
        b[3] as u32,
        b[4] as u32,
        b[5] as u32,
        b[6] as u32,
    );
    NaiveDate::from_ymd_opt(y, mo, d)
        .and_then(|date| date.and_hms_opt(h, mi, s))
        .map(|dt| dt.and_utc().timestamp())
        .ok_or_else(|| Error::corrupt(format!("invalid date {y}-{mo}-{d} {h}:{mi}:{s}")))
}

fn time_unit_seconds(code: u8) -> Option<i64> {
    Some(match code {
        0 => 60,
        1 => 3600,
        2 => 86400,
        10 => 3 * 3600,
        11 => 6 * 3600,
        12 => 12 * 3600,
        13 => 1,
        _ => return None,
    })
}

// ---------------------------------------------------------------------------
// Message scan

#[derive(Clone, Copy, Debug)]
struct Span {
    offset: u64,
    len: u64,
}

/// What the gateway needs to know about one GRIB2 field.
#[derive(Clone, Debug)]
struct Field {
    discipline: u8,
    category: u8,
    number: u8,
    prod_template: u16,
    stat_process: Option<u8>,
    surface_type: u8,
    level: Option<f64>,
    member: Option<u8>,
    valid_time: i64,
    grid: usize,
    num_points: usize,
    packing_template: u16,
    sec5: Span,
    sec6: Span,
    sec7: Span,
}

/// The fields of section 4 the gateway uses.
#[derive(Clone, Debug)]
struct Product {
    template: u16,
    category: u8,
    number: u8,
    stat_process: Option<u8>,
    surface_type: u8,
    level: Option<f64>,
    member: Option<u8>,
    time: ProductTime,
}

fn parse_product(s4: &[u8]) -> Result<Product> {
    need(s4, 9, "section 4")?;
    let template = be_u16(&s4[7..9]);
    if !matches!(template, 0 | 1 | 8 | 11) {
        return Err(Error::unsupported(format!(
            "product definition template 4.{template}"
        )));
    }
    need(s4, 34, "section 4")?;
    let category = s4[9];
    let number = s4[10];
    let unit = s4[17];
    let forecast = sm32(&s4[18..22]);
    let surface_type = s4[22];
    let scale = s4[23];
    let scaled = &s4[24..28];
    let level = if surface_type == 255 || scale == 0xff || be_u32(scaled) == u32::MAX {
        None
    } else {
        Some(sm32(scaled) as f64 * 10f64.powi(-sm8(scale)))
    };
    let member = if matches!(template, 1 | 11) {
        need(s4, 37, "section 4")?;
        Some(s4[35])
    } else {
        None
    };
    let (end_index, stat_index) = match template {
        8 => (Some(34), 46),
        11 => (Some(37), 49),
        _ => (None, 0),
    };
    let time = match end_index {
        Some(i) => {
            need(s4, stat_index + 1, "section 4")?;
            ProductTime::End(datetime(&s4[i..i + 7])?)
        }
        None => {
            let seconds = time_unit_seconds(unit)
                .ok_or_else(|| Error::unsupported(format!("forecast time unit code {unit}")))?;
            ProductTime::Forecast(forecast * seconds)
        }
    };
    Ok(Product {
        template,
        category,
        number,
        stat_process: end_index.map(|_| s4[stat_index]),
        surface_type,
        level,
        member,
        time,
    })
}

#[derive(Clone, Copy, Debug)]
enum ProductTime {
    /// Seconds after the reference time.
    Forecast(i64),
    /// Absolute end of the statistical period.
    End(i64),
}

struct Scan {
    fields: Vec<Field>,
    grids: Vec<Vec<u8>>,
    centre: Option<u16>,
    warnings: Vec<String>,
}

fn scan(file: &SourceFile) -> Result<Scan> {
    let mut out = Scan {
        fields: Vec::new(),
        grids: Vec::new(),
        centre: None,
        warnings: Vec::new(),
    };
    let mut grid_ids: HashMap<Vec<u8>, usize> = HashMap::new();
    let len = file.len();
    let mut pos = 0u64;
    while pos + 16 <= len {
        let head = file.read_at(pos, 16)?;
        if &head[..4] != b"GRIB" {
            // Skip anything between messages (e.g. padding or WMO headers).
            match find_magic(file, pos + 1)? {
                Some(next) => {
                    pos = next;
                    continue;
                }
                None => break,
            }
        }
        let edition = head[7];
        if edition == 1 {
            let total = u32::from_be_bytes([0, head[4], head[5], head[6]]) as u64;
            out.warnings.push(format!(
                "message at offset {pos}: GRIB edition 1 is not served yet"
            ));
            pos += total.max(16);
            continue;
        }
        if edition != 2 {
            out.warnings.push(format!(
                "message at offset {pos}: unknown GRIB edition {edition}"
            ));
            break;
        }
        let discipline = head[6];
        let total = u64::from_be_bytes(head[8..16].try_into().unwrap());
        let end = pos + total;
        if end > len {
            out.warnings
                .push(format!("message at offset {pos} is truncated"));
            break;
        }
        if let Err(e) = scan_message(file, pos, end, discipline, &mut out, &mut grid_ids) {
            out.warnings.push(format!("message at offset {pos}: {e}"));
        }
        pos = end;
    }
    Ok(out)
}

fn find_magic(file: &SourceFile, from: u64) -> Result<Option<u64>> {
    const WINDOW: usize = 64 * 1024;
    let mut start = from;
    while start < file.len() {
        let buf = file.read_at_most(start, WINDOW + 3)?;
        if let Some(i) = buf.windows(4).position(|w| w == b"GRIB") {
            return Ok(Some(start + i as u64));
        }
        if buf.len() <= 3 {
            break;
        }
        start += (buf.len() - 3) as u64;
    }
    Ok(None)
}

fn scan_message(
    file: &SourceFile,
    start: u64,
    end: u64,
    discipline: u8,
    out: &mut Scan,
    grid_ids: &mut HashMap<Vec<u8>, usize>,
) -> Result<()> {
    let mut p = start + 16;
    let mut ref_time: Option<i64> = None;
    let mut grid: Option<(usize, usize)> = None; // (grid id, number of points)
    let mut product = None;
    let mut sec5: Option<(Span, u16)> = None;
    let mut sec6: Option<Span> = None;
    let mut last_bitmap: Option<Span> = None;
    while p + 4 <= end {
        let h = file.read_at_most(p, 5)?;
        if h.len() >= 4 && &h[..4] == b"7777" {
            break;
        }
        if h.len() < 5 {
            return Err(Error::corrupt("section header cut short"));
        }
        let slen = be_u32(&h[..4]) as u64;
        let snum = h[4];
        if slen < 5 || p + slen > end {
            return Err(Error::corrupt(format!(
                "section {snum} has bad length {slen}"
            )));
        }
        let span = Span {
            offset: p,
            len: slen,
        };
        match snum {
            1 => {
                let s1 = file.read_at(p, slen as usize)?;
                need(&s1, 19, "section 1")?;
                out.centre.get_or_insert(be_u16(&s1[5..7]));
                ref_time = Some(datetime(&s1[12..19])?);
            }
            3 => {
                let s3 = file.read_at(p, slen as usize)?;
                need(&s3, 14, "section 3")?;
                let points = be_u32(&s3[6..10]) as usize;
                let key = s3[5..].to_vec();
                let next = grid_ids.len();
                let id = *grid_ids.entry(key.clone()).or_insert_with(|| {
                    out.grids.push(key);
                    next
                });
                grid = Some((id, points));
            }
            4 => {
                let s4 = file.read_at(p, slen as usize)?;
                product = Some(parse_product(&s4));
            }
            5 => {
                let s5 = file.read_at(p, slen as usize)?;
                need(&s5, 11, "section 5")?;
                sec5 = Some((span, be_u16(&s5[9..11])));
            }
            6 => {
                let s6 = file.read_at(p, 6)?;
                sec6 = Some(match s6[5] {
                    0 => {
                        last_bitmap = Some(span);
                        span
                    }
                    254 => last_bitmap.ok_or_else(|| {
                        Error::corrupt("bitmap refers to a previous bitmap that does not exist")
                    })?,
                    255 => span,
                    other => {
                        return Err(Error::unsupported(format!("bitmap indicator {other}")));
                    }
                });
            }
            7 => {
                let fields = (|| -> Result<Field> {
                    let ref_time = ref_time.ok_or_else(|| Error::corrupt("missing section 1"))?;
                    let (grid, num_points) =
                        grid.ok_or_else(|| Error::corrupt("missing section 3"))?;
                    let p = match product
                        .as_ref()
                        .ok_or_else(|| Error::corrupt("missing section 4"))?
                    {
                        Ok(p) => p.clone(),
                        Err(e) => return Err(Error::unsupported(e.to_string())),
                    };
                    let (sec5, packing_template) =
                        sec5.ok_or_else(|| Error::corrupt("missing section 5"))?;
                    let sec6 = sec6.ok_or_else(|| Error::corrupt("missing section 6"))?;
                    Ok(Field {
                        discipline,
                        category: p.category,
                        number: p.number,
                        prod_template: p.template,
                        stat_process: p.stat_process,
                        surface_type: p.surface_type,
                        level: p.level,
                        member: p.member,
                        valid_time: match p.time {
                            ProductTime::Forecast(s) => ref_time + s,
                            ProductTime::End(t) => t,
                        },
                        grid,
                        num_points,
                        packing_template,
                        sec5,
                        sec6,
                        sec7: span,
                    })
                })();
                match fields {
                    Ok(f) => out.fields.push(f),
                    Err(e) => out
                        .warnings
                        .push(format!("field in message at offset {start}: {e}")),
                }
            }
            _ => {}
        }
        p += slen;
    }
    Ok(())
}

/// Decode the values of the first field of one GRIB2 message held in memory,
/// as kerchunk references hand them over. Points the bitmap masks are NaN.
pub fn decode_message(msg: &[u8]) -> Result<Vec<f32>> {
    if msg.len() < 16 || &msg[..4] != b"GRIB" {
        return Err(Error::corrupt("not a GRIB message"));
    }
    if msg[7] != 2 {
        return Err(Error::unsupported(format!(
            "GRIB edition {} (only GRIB2 is decoded)",
            msg[7]
        )));
    }
    let total = u64::from_be_bytes(msg[8..16].try_into().unwrap());
    let end = msg.len().min(usize::try_from(total).unwrap_or(usize::MAX));
    let mut p = 16;
    let mut points: Option<usize> = None;
    let mut sec5: Option<&[u8]> = None;
    let mut sec6: Option<&[u8]> = None;
    let mut last_bitmap: Option<&[u8]> = None;
    while p + 5 <= end {
        if &msg[p..p + 4] == b"7777" {
            break;
        }
        let len = be_u32(&msg[p..p + 4]) as usize;
        let num = msg[p + 4];
        if len < 5 || p + len > end {
            return Err(Error::corrupt(format!(
                "section {num} has bad length {len}"
            )));
        }
        let section = &msg[p..p + len];
        match num {
            3 => {
                need(section, 14, "section 3")?;
                points = Some(be_u32(&section[6..10]) as usize);
            }
            5 => sec5 = Some(section),
            6 => {
                need(section, 6, "section 6")?;
                sec6 = Some(match section[5] {
                    0 => {
                        last_bitmap = Some(section);
                        section
                    }
                    254 => last_bitmap.ok_or_else(|| {
                        Error::corrupt("bitmap refers to a previous bitmap that does not exist")
                    })?,
                    255 => section,
                    other => {
                        return Err(Error::unsupported(format!("bitmap indicator {other}")));
                    }
                });
            }
            7 => {
                let points = points.ok_or_else(|| Error::corrupt("missing section 3"))?;
                let s5 = sec5.ok_or_else(|| Error::corrupt("missing section 5"))?;
                let s6 = sec6.ok_or_else(|| Error::corrupt("missing section 6"))?;
                let decoder =
                    Grib2SubmessageDecoder::new(points, s5.to_vec(), s6.to_vec(), section.to_vec())
                        .map_err(|e| Error::other(format!("GRIB decode: {e}")))?;
                let values: Vec<f32> = decoder
                    .dispatch()
                    .map_err(|e| Error::other(format!("GRIB decode: {e}")))?
                    .collect();
                if values.len() != points {
                    return Err(Error::corrupt(format!(
                        "decoded {} values, expected {points}",
                        values.len()
                    )));
                }
                return Ok(values);
            }
            _ => {}
        }
        p += len;
    }
    Err(Error::corrupt("GRIB message without a data section"))
}

// ---------------------------------------------------------------------------
// Grids and coordinates

#[derive(Clone, Debug)]
enum Grid {
    /// Regular latitude/longitude or regular Gaussian grid.
    Regular { lat: Vec<f64>, lon: Vec<f64> },
    /// Reduced ("quasi-regular") Gaussian grid: one row per latitude.
    Reduced {
        lats: Vec<f64>,
        pl: Vec<u32>,
        lon_first: f64,
        lon_last: f64,
        global: bool,
    },
    /// Anything else: served as a flat `values` dimension without coordinates.
    Unknown { points: u64, template: u16 },
}

impl Grid {
    fn points(&self) -> u64 {
        match self {
            Grid::Regular { lat, lon } => (lat.len() * lon.len()) as u64,
            Grid::Reduced { pl, .. } => pl.iter().map(|n| *n as u64).sum(),
            Grid::Unknown { points, .. } => *points,
        }
    }

    fn short_name(&self) -> String {
        match self {
            Grid::Regular { .. } => "regular".into(),
            Grid::Reduced { .. } => "reduced_gg".into(),
            Grid::Unknown { template, .. } => format!("template 3.{template}"),
        }
    }
}

/// `n` = number of latitudes between a pole and the equator. Returns the
/// 2n Gaussian latitudes in degrees, north to south.
pub fn gaussian_latitudes(n: usize) -> Vec<f64> {
    static CACHE: OnceLock<gauss::Memo> = OnceLock::new();
    CACHE.get_or_init(gauss::Memo::default).get(n)
}

mod gauss {
    use std::collections::HashMap;
    use std::f64::consts::PI;
    use std::sync::{Arc, Mutex};

    #[derive(Default)]
    pub struct Memo(Mutex<HashMap<usize, Arc<Vec<f64>>>>);

    impl Memo {
        pub fn get(&self, n: usize) -> Vec<f64> {
            if let Some(v) = self.0.lock().unwrap().get(&n) {
                return v.as_ref().clone();
            }
            let v = Arc::new(compute(n));
            self.0.lock().unwrap().insert(n, v.clone());
            v.as_ref().clone()
        }
    }

    /// Roots of the Legendre polynomial of degree 2n, by Newton iteration.
    fn compute(n: usize) -> Vec<f64> {
        let nlat = 2 * n;
        let mut lats = vec![0.0; nlat];
        for i in 0..n {
            let mut z = (PI * (i as f64 + 0.75) / (nlat as f64 + 0.5)).cos();
            for _ in 0..100 {
                let (mut p1, mut p2) = (1.0f64, 0.0f64);
                for j in 1..=nlat {
                    let p3 = p2;
                    p2 = p1;
                    let jf = j as f64;
                    p1 = ((2.0 * jf - 1.0) * z * p2 - (jf - 1.0) * p3) / jf;
                }
                let pp = nlat as f64 * (z * p1 - p2) / (z * z - 1.0);
                let dz = p1 / pp;
                z -= dz;
                if dz.abs() < 1e-15 {
                    break;
                }
            }
            let lat = z.asin().to_degrees();
            lats[i] = lat;
            lats[nlat - 1 - i] = -lat;
        }
        lats
    }
}

fn linspace(first: f64, last: f64, n: usize) -> Vec<f64> {
    if n <= 1 {
        return vec![first; n];
    }
    let step = (last - first) / (n as f64 - 1.0);
    (0..n).map(|i| first + step * i as f64).collect()
}

fn parse_grid(s3: &[u8]) -> Result<Grid> {
    // `s3` is section 3 without its 5-byte header (octet 6 onwards).
    let points = be_u32(&s3[1..5]) as u64;
    let list_octets = s3[5] as usize;
    let template = be_u16(&s3[7..9]);
    if !matches!(template, 0 | 40) || s3.len() < 67 {
        return Ok(Grid::Unknown { points, template });
    }
    let t = &s3[9..]; // template, starts at octet 15
    let ni = be_u32(&t[16..20]);
    let nj = be_u32(&t[20..24]) as usize;
    let basic = be_u32(&t[24..28]);
    let subdiv = be_u32(&t[28..32]);
    let unit = if basic == 0 || basic == u32::MAX || subdiv == 0 || subdiv == u32::MAX {
        1e-6
    } else {
        basic as f64 / subdiv as f64
    };
    let la1 = sm32(&t[32..36]) as f64 * unit;
    let lo1 = be_u32(&t[36..40]) as f64 * unit;
    let la2 = sm32(&t[41..45]) as f64 * unit;
    let mut lo2 = be_u32(&t[45..49]) as f64 * unit;
    let n_or_dj = be_u32(&t[53..57]);
    let scan = t[57];
    if scan & 0x30 != 0 {
        return Err(Error::unsupported(format!(
            "scanning mode {scan:#04x} (column-major or boustrophedonic)"
        )));
    }
    let minus_i = scan & 0x80 != 0;
    if !minus_i && lo2 < lo1 {
        lo2 += 360.0;
    }
    let gaussian_rows = |n: usize| -> Vec<f64> {
        let all = gaussian_latitudes(n);
        let first = all
            .iter()
            .enumerate()
            .min_by(|a, b| (a.1 - la1).abs().total_cmp(&(b.1 - la1).abs()))
            .map(|(i, _)| i)
            .unwrap_or(0);
        let plus_j = scan & 0x40 != 0;
        (0..nj)
            .map(|k| {
                let i = if plus_j {
                    first as isize - k as isize
                } else {
                    first as isize + k as isize
                };
                all[i.clamp(0, all.len() as isize - 1) as usize]
            })
            .collect()
    };
    if ni == u32::MAX {
        // Reduced grid: list of points per row follows the template.
        if template != 40 || list_octets == 0 {
            return Ok(Grid::Unknown { points, template });
        }
        let list = &s3[9 + 58..];
        if list.len() < nj * list_octets {
            return Err(Error::corrupt(
                "reduced grid: list of points per row is too short",
            ));
        }
        let pl: Vec<u32> = list
            .chunks_exact(list_octets)
            .take(nj)
            .map(|c| c.iter().fold(0u32, |acc, b| (acc << 8) | *b as u32))
            .collect();
        let max_pl = pl.iter().copied().max().unwrap_or(1).max(1) as f64;
        let global = (lo2 - lo1) >= 360.0 - 360.0 / max_pl - 1e-6;
        return Ok(Grid::Reduced {
            lats: gaussian_rows(n_or_dj as usize),
            pl,
            lon_first: lo1,
            lon_last: lo2,
            global,
        });
    }
    let ni = ni as usize;
    let lon = if minus_i {
        linspace(lo1, if lo2 > lo1 { lo2 - 360.0 } else { lo2 }, ni)
    } else {
        linspace(lo1, lo2, ni)
    };
    let lat = if template == 40 {
        gaussian_rows(n_or_dj as usize)
    } else {
        linspace(la1, la2, nj)
    };
    Ok(Grid::Regular { lat, lon })
}

/// Latitude or longitude of every point of a reduced Gaussian grid,
/// computed on demand for the requested chunk.
struct ReducedCoordSource {
    grid: Arc<Grid>,
    latitude: bool,
    chunk_len: u64,
    total: u64,
}

impl ArraySource for ReducedCoordSource {
    fn native_encoding(&self) -> Option<Encoding> {
        None
    }

    fn fetch(&self, idx: &[u64], _prefer_native: bool) -> Result<Chunk> {
        let Grid::Reduced {
            lats,
            pl,
            lon_first,
            lon_last,
            global,
        } = self.grid.as_ref()
        else {
            return Err(Error::other("not a reduced grid"));
        };
        let start = idx[0] * self.chunk_len;
        let end = (start + self.chunk_len).min(self.total);
        let mut out = Vec::with_capacity(self.chunk_len as usize * 8);
        // Find the row containing `start`.
        let mut row = 0usize;
        let mut row_start = 0u64;
        while row < pl.len() && row_start + pl[row] as u64 <= start {
            row_start += pl[row] as u64;
            row += 1;
        }
        let mut i = start;
        while i < end && row < pl.len() {
            let n = pl[row] as u64;
            let k = (i - row_start) as f64;
            let value = if self.latitude {
                lats[row]
            } else if *global {
                lon_first + k * 360.0 / n as f64
            } else if n > 1 {
                lon_first + k * (lon_last - lon_first) / (n as f64 - 1.0)
            } else {
                *lon_first
            };
            out.extend(value.to_le_bytes());
            i += 1;
            if i - row_start >= n {
                row_start += n;
                row += 1;
            }
        }
        out.resize(self.chunk_len as usize * 8, 0);
        Ok(Chunk::Raw(out))
    }

    fn describe(&self) -> String {
        format!(
            "computed {} of a reduced Gaussian grid",
            if self.latitude {
                "latitudes"
            } else {
                "longitudes"
            }
        )
    }
}

// ---------------------------------------------------------------------------
// Data arrays

struct FieldSource {
    file: Arc<SourceFile>,
    identity: FileIdentity,
    fields: Arc<Vec<Field>>,
    /// Indices along the leading (non-spatial) dimensions -> field.
    lookup: HashMap<Vec<u64>, usize>,
    leading: usize,
    /// Spatial shape: `[nj, ni]` or `[npoints]`.
    spatial: Vec<u64>,
    spatial_chunks: Vec<u64>,
}

impl FieldSource {
    fn decode(&self, field: &Field) -> Result<Arc<Vec<f32>>> {
        let key = (self.identity, field.sec7.offset);
        decode_cache()
            .try_get_with(key, || -> Result<Arc<Vec<f32>>> {
                let s5 = self
                    .file
                    .read_at(field.sec5.offset, field.sec5.len as usize)?;
                let s6 = self
                    .file
                    .read_at(field.sec6.offset, field.sec6.len as usize)?;
                let s7 = self
                    .file
                    .read_at(field.sec7.offset, field.sec7.len as usize)?;
                let decoder = Grib2SubmessageDecoder::new(field.num_points, s5, s6, s7)
                    .map_err(|e| Error::other(format!("GRIB decode: {e}")))?;
                let values: Vec<f32> = decoder
                    .dispatch()
                    .map_err(|e| Error::other(format!("GRIB decode: {e}")))?
                    .collect();
                if values.len() != field.num_points {
                    return Err(Error::corrupt(format!(
                        "decoded {} values, expected {}",
                        values.len(),
                        field.num_points
                    )));
                }
                Ok(Arc::new(values))
            })
            .map_err(|e: Arc<Error>| Error::other(e.to_string()))
    }
}

impl ArraySource for FieldSource {
    fn native_encoding(&self) -> Option<Encoding> {
        None
    }

    fn fetch(&self, idx: &[u64], _prefer_native: bool) -> Result<Chunk> {
        let (lead, spatial_idx) = idx.split_at(self.leading);
        let Some(field) = self.lookup.get(lead).map(|i| &self.fields[*i]) else {
            return Ok(Chunk::Missing);
        };
        let values = self.decode(field)?;
        let chunk_len: u64 = self.spatial_chunks.iter().product();
        // Spatial chunks only split the first spatial dimension, so a chunk
        // is one contiguous run of the decoded field.
        let (start, end) = if self.spatial.len() == 2 {
            let ni = self.spatial[1];
            let rows = self.spatial_chunks[0];
            let r0 = spatial_idx[0] * rows;
            let r1 = (r0 + rows).min(self.spatial[0]);
            (r0 * ni, r1 * ni)
        } else {
            let s = spatial_idx[0] * chunk_len;
            (s, (s + chunk_len).min(self.spatial[0]))
        };
        let mut out = Vec::with_capacity(chunk_len as usize * 4);
        for v in &values[start as usize..end as usize] {
            out.extend(v.to_le_bytes());
        }
        while out.len() < chunk_len as usize * 4 {
            out.extend(f32::NAN.to_le_bytes());
        }
        Ok(Chunk::Raw(out))
    }

    fn describe(&self) -> String {
        format!("{} GRIB2 fields, decoded on demand", self.lookup.len())
    }
}

/// Short names for common WMO parameters: (discipline, category, number).
fn parameter_name(d: u8, c: u8, n: u8) -> Option<(&'static str, &'static str, &'static str)> {
    Some(match (d, c, n) {
        (0, 0, 0) => ("t", "Temperature", "K"),
        (0, 0, 6) => ("dpt", "Dew point temperature", "K"),
        (0, 1, 0) => ("q", "Specific humidity", "kg kg**-1"),
        (0, 1, 1) => ("r", "Relative humidity", "%"),
        (0, 1, 8) => ("tp", "Total precipitation", "kg m**-2"),
        (0, 2, 2) => ("u", "U component of wind", "m s**-1"),
        (0, 2, 3) => ("v", "V component of wind", "m s**-1"),
        (0, 2, 8) => ("w", "Vertical velocity", "Pa s**-1"),
        (0, 3, 0) => ("sp", "Pressure", "Pa"),
        (0, 3, 1) => ("prmsl", "Pressure reduced to MSL", "Pa"),
        (0, 3, 4) => ("z", "Geopotential", "m**2 s**-2"),
        (0, 3, 5) => ("gh", "Geopotential height", "gpm"),
        (0, 6, 1) => ("tcc", "Total cloud cover", "%"),
        (2, 0, 0) => ("lsm", "Land cover", "Proportion"),
        (10, 2, 0) => ("siconc", "Ice cover", "Proportion"),
        (10, 2, 1) => ("sithick", "Ice thickness", "m"),
        _ => return None,
    })
}

/// Name, conversion factor and attributes of a level coordinate.
fn level_coordinate(surface_type: u8) -> (String, f64, Map<String, Value>) {
    let mut attrs = Map::new();
    let (name, factor) = match surface_type {
        1 => ("surface", 1.0),
        100 => {
            attrs.insert("units".into(), json!("hPa"));
            attrs.insert("positive".into(), json!("down"));
            attrs.insert("standard_name".into(), json!("air_pressure"));
            ("isobaricInhPa", 0.01)
        }
        102 => ("heightAboveSea", 1.0),
        103 => {
            attrs.insert("units".into(), json!("m"));
            ("heightAboveGround", 1.0)
        }
        105 => ("hybrid", 1.0),
        106 => {
            attrs.insert("units".into(), json!("m"));
            ("depthBelowLandLayer", 1.0)
        }
        160 => {
            attrs.insert("units".into(), json!("m"));
            ("depthBelowSea", 1.0)
        }
        other => return (format!("level_{other}"), 1.0, attrs),
    };
    attrs.insert("long_name".into(), json!(name));
    (name.to_string(), factor, attrs)
}

fn time_attrs() -> Map<String, Value> {
    let mut a = Map::new();
    a.insert("units".into(), json!("seconds since 1970-01-01 00:00:00"));
    a.insert("calendar".into(), json!("proleptic_gregorian"));
    a.insert("standard_name".into(), json!("time"));
    a.insert("long_name".into(), json!("time"));
    a
}

fn iso(t: i64) -> String {
    Utc.timestamp_opt(t, 0)
        .single()
        .map(|d| d.format("%Y-%m-%dT%H:%M:%S").to_string())
        .unwrap_or_else(|| t.to_string())
}

fn f64_array(values: &[f64]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// Allocates coordinate names: equal value sets share one name, different
/// value sets under the same base name get a numeric suffix.
#[derive(Default)]
struct Coordinates {
    by_name: HashMap<String, Vec<u64>>,
    arrays: Vec<Array>,
}

impl Coordinates {
    /// Name for a coordinate whose values are identified by `key`, and
    /// whether the name is new.
    fn reserve(&mut self, base: &str, key: Vec<u64>) -> (String, bool) {
        for name in std::iter::once(base.to_string()).chain((1..).map(|i| format!("{base}_{i}"))) {
            match self.by_name.get(&name) {
                Some(existing) if *existing == key => return (name, false),
                Some(_) => continue,
                None => {
                    self.by_name.insert(name.clone(), key);
                    return (name, true);
                }
            }
        }
        unreachable!("the name iterator is infinite")
    }

    /// Like [`Coordinates::reserve`], and create the coordinate array when
    /// the name is new.
    fn add(&mut self, base: &str, key: Vec<u64>, make: impl FnOnce(&str) -> Array) -> String {
        let (name, new) = self.reserve(base, key);
        if new {
            self.arrays.push(make(&name));
        }
        name
    }
}

fn inline_array(
    name: &str,
    dims: Vec<String>,
    raw: Vec<u8>,
    dtype: DType,
    attrs: Map<String, Value>,
    n: u64,
) -> Array {
    Array {
        name: name.to_string(),
        dims,
        shape: vec![n],
        chunks: vec![n.max(1)],
        dtype,
        fill_value: FillValue::Null,
        attrs,
        source: Arc::new(InlineSource {
            raw,
            label: "computed coordinate".into(),
        }),
    }
}

pub fn open(path: &Path) -> Result<Dataset> {
    let file = SourceFile::open(path)?;
    let identity = FileIdentity::of(path)?;
    let scan = scan(&file)?;
    let mut dataset = Dataset {
        format: "grib2".to_string(),
        warnings: scan.warnings,
        ..Default::default()
    };
    dataset.attrs.insert("GRIB_edition".into(), json!(2));
    if let Some(c) = scan.centre {
        dataset.attrs.insert("GRIB_centre".into(), json!(c));
    }
    dataset.attrs.insert("Conventions".into(), json!("CF-1.7"));

    let grids: Vec<Result<Arc<Grid>>> = scan
        .grids
        .iter()
        .map(|g| parse_grid(g).map(Arc::new))
        .collect();
    let fields = Arc::new(scan.fields);

    // Group fields into variables.
    type VarKey = (u8, u8, u8, u8, usize, u16, Option<u8>);
    let mut groups: BTreeMap<VarKey, Vec<usize>> = BTreeMap::new();
    for (i, f) in fields.iter().enumerate() {
        groups
            .entry((
                f.discipline,
                f.category,
                f.number,
                f.surface_type,
                f.grid,
                f.prod_template,
                f.stat_process,
            ))
            .or_default()
            .push(i);
    }

    let mut coords = Coordinates::default();
    let mut grid_dims: HashMap<usize, (Vec<String>, Vec<u64>)> = HashMap::new();
    let mut data_arrays: Vec<Array> = Vec::new();
    let mut used_names: BTreeSet<String> = BTreeSet::new();

    for ((d, c, n, surface, grid_id, template, stat), members) in groups {
        let grid = match &grids[grid_id] {
            Ok(g) => g.clone(),
            Err(e) => {
                dataset.warnings.push(format!("parameter {d}.{c}.{n}: {e}"));
                continue;
            }
        };
        if grid.points() != fields[members[0]].num_points as u64 {
            dataset.warnings.push(format!(
                "parameter {d}.{c}.{n}: grid describes {} points but the field has {}",
                grid.points(),
                fields[members[0]].num_points
            ));
            continue;
        }

        // Spatial dimensions and coordinates, shared per grid.
        let (spatial_dims, spatial_shape) = grid_dims
            .entry(grid_id)
            .or_insert_with(|| spatial_layout(&grid, grid_id, &mut coords))
            .clone();

        // Leading dimensions: ensemble member, valid time, level.
        let members_set: BTreeSet<u8> = members.iter().filter_map(|i| fields[*i].member).collect();
        let times: BTreeSet<i64> = members.iter().map(|i| fields[*i].valid_time).collect();
        let levels: BTreeSet<u64> = members
            .iter()
            .filter_map(|i| fields[*i].level.map(f64::to_bits))
            .collect();
        let mut levels_sorted: Vec<f64> = levels.iter().map(|b| f64::from_bits(*b)).collect();
        levels_sorted.sort_by(f64::total_cmp);
        let members_sorted: Vec<u8> = members_set.iter().copied().collect();
        let times_sorted: Vec<i64> = times.iter().copied().collect();

        let mut attrs = Map::new();
        let (default_name, long_name, units) = parameter_name(d, c, n)
            .map(|(a, b, u)| (a.to_string(), Some(b), Some(u)))
            .unwrap_or_else(|| (format!("var{d}_{c}_{n}"), None, None));
        if let Some(l) = long_name {
            attrs.insert("long_name".into(), json!(l));
        }
        if let Some(u) = units {
            attrs.insert("units".into(), json!(u));
        }
        attrs.insert("GRIB_discipline".into(), json!(d));
        attrs.insert("GRIB_parameterCategory".into(), json!(c));
        attrs.insert("GRIB_parameterNumber".into(), json!(n));
        attrs.insert("GRIB_typeOfFirstFixedSurface".into(), json!(surface));
        attrs.insert(
            "GRIB_productDefinitionTemplateNumber".into(),
            json!(template),
        );
        if let Some(s) = stat {
            attrs.insert("GRIB_typeOfStatisticalProcessing".into(), json!(s));
        }
        attrs.insert(
            "GRIB_dataRepresentationTemplateNumber".into(),
            json!(fields[members[0]].packing_template),
        );
        attrs.insert("GRIB_gridType".into(), json!(grid.short_name()));

        let mut dims: Vec<String> = Vec::new();
        let mut shape: Vec<u64> = Vec::new();
        let mut axes: Vec<Axis> = Vec::new();

        if members_sorted.len() > 1 {
            let key: Vec<u64> = members_sorted.iter().map(|m| *m as u64).collect();
            let values: Vec<i64> = members_sorted.iter().map(|m| *m as i64).collect();
            let name = coords.add("number", key, |name| {
                let mut a = Map::new();
                a.insert("long_name".into(), json!("ensemble member numerical id"));
                inline_array(
                    name,
                    vec![name.to_string()],
                    values.iter().flat_map(|v| v.to_le_bytes()).collect(),
                    DType::i8_le(),
                    a,
                    values.len() as u64,
                )
            });
            dims.push(name);
            shape.push(members_sorted.len() as u64);
            axes.push(Axis::Member(members_sorted.clone()));
        } else if let Some(m) = members_sorted.first() {
            attrs.insert("GRIB_perturbationNumber".into(), json!(m));
        }
        if times_sorted.len() > 1 {
            let key: Vec<u64> = times_sorted.iter().map(|t| *t as u64).collect();
            let values = times_sorted.clone();
            let name = coords.add("time", key, |name| {
                inline_array(
                    name,
                    vec![name.to_string()],
                    values.iter().flat_map(|v| v.to_le_bytes()).collect(),
                    DType::i8_le(),
                    time_attrs(),
                    values.len() as u64,
                )
            });
            dims.push(name);
            shape.push(times_sorted.len() as u64);
            axes.push(Axis::Time(times_sorted.clone()));
        } else if let Some(t) = times_sorted.first() {
            attrs.insert("GRIB_validTime".into(), json!(iso(*t)));
        }
        let (level_base, factor, level_attrs) = level_coordinate(surface);
        if levels_sorted.len() > 1 {
            let key: Vec<u64> = levels_sorted.iter().map(|v| v.to_bits()).collect();
            let values: Vec<f64> = levels_sorted.iter().map(|v| v * factor).collect();
            let name = coords.add(&level_base, key, |name| {
                inline_array(
                    name,
                    vec![name.to_string()],
                    f64_array(&values),
                    DType::f8_le(),
                    level_attrs.clone(),
                    values.len() as u64,
                )
            });
            dims.push(name);
            shape.push(levels_sorted.len() as u64);
            axes.push(Axis::Level(levels_sorted.clone()));
        } else if let Some(l) = levels_sorted.first() {
            attrs.insert("GRIB_level".into(), float_to_json(l * factor));
        }
        attrs.insert("GRIB_typeOfLevel".into(), json!(level_base));

        // Map leading indices to fields.
        let mut lookup: HashMap<Vec<u64>, usize> = HashMap::new();
        let mut duplicates = 0usize;
        for i in &members {
            let f = &fields[*i];
            let key: Vec<u64> = axes.iter().map(|axis| axis.index(f).unwrap_or(0)).collect();
            if lookup.insert(key, *i).is_some() {
                duplicates += 1;
            }
        }
        let leading = dims.len();
        dims.extend(spatial_dims.iter().cloned());
        shape.extend(spatial_shape.iter().copied());
        let spatial_chunks: Vec<u64> = if spatial_shape.len() == 2 {
            let ni = spatial_shape[1].max(1);
            vec![
                (SPATIAL_CHUNK_ELEMS / ni).clamp(1, spatial_shape[0].max(1)),
                ni,
            ]
        } else {
            vec![spatial_shape[0].clamp(1, SPATIAL_CHUNK_ELEMS)]
        };
        let mut chunks = vec![1u64; leading];
        chunks.extend(spatial_chunks.iter().copied());
        if matches!(grid.as_ref(), Grid::Reduced { .. }) {
            attrs.insert("coordinates".into(), json!("latitude longitude"));
        }

        let mut name = default_name.clone();
        if used_names.contains(&name) {
            name = format!("{default_name}_{level_base}");
            let mut k = 1;
            while used_names.contains(&name) {
                name = format!("{default_name}_{level_base}_{k}");
                k += 1;
            }
        }
        used_names.insert(name.clone());
        if duplicates > 0 {
            dataset.warnings.push(format!(
                "{name}: {duplicates} fields share coordinates with another field and are hidden"
            ));
        }
        data_arrays.push(Array {
            name: name.clone(),
            dims,
            shape,
            chunks,
            dtype: DType::f4_le(),
            fill_value: FillValue::Float(f64::NAN),
            attrs,
            source: Arc::new(FieldSource {
                file: file.clone(),
                identity,
                fields: fields.clone(),
                lookup,
                leading,
                spatial: spatial_shape.clone(),
                spatial_chunks,
            }),
        });
    }

    for array in coords.arrays {
        dataset.arrays.insert(array.name.clone(), array);
    }
    for array in data_arrays {
        dataset.arrays.insert(array.name.clone(), array);
    }
    Ok(dataset)
}

enum Axis {
    Member(Vec<u8>),
    Time(Vec<i64>),
    Level(Vec<f64>),
}

impl Axis {
    fn index(&self, f: &Field) -> Option<u64> {
        match self {
            Axis::Member(v) => v.iter().position(|m| Some(*m) == f.member),
            Axis::Time(v) => v.iter().position(|t| *t == f.valid_time),
            Axis::Level(v) => v
                .iter()
                .position(|l| Some(l.to_bits()) == f.level.map(f64::to_bits)),
        }
        .map(|i| i as u64)
    }
}

fn spatial_layout(
    grid: &Arc<Grid>,
    grid_id: usize,
    coords: &mut Coordinates,
) -> (Vec<String>, Vec<u64>) {
    let tag = grid_id as u64;
    match grid.as_ref() {
        Grid::Regular { lat, lon } => {
            let mut key = vec![tag];
            key.extend(lat.iter().map(|v| v.to_bits()));
            let lat_vals = lat.clone();
            let lat_name = coords.add("latitude", key, |name| {
                let mut a = Map::new();
                a.insert("units".into(), json!("degrees_north"));
                a.insert("standard_name".into(), json!("latitude"));
                a.insert("long_name".into(), json!("latitude"));
                inline_array(
                    name,
                    vec![name.to_string()],
                    f64_array(&lat_vals),
                    DType::f8_le(),
                    a,
                    lat_vals.len() as u64,
                )
            });
            let mut key = vec![tag];
            key.extend(lon.iter().map(|v| v.to_bits()));
            let lon_vals = lon.clone();
            let lon_name = coords.add("longitude", key, |name| {
                let mut a = Map::new();
                a.insert("units".into(), json!("degrees_east"));
                a.insert("standard_name".into(), json!("longitude"));
                a.insert("long_name".into(), json!("longitude"));
                inline_array(
                    name,
                    vec![name.to_string()],
                    f64_array(&lon_vals),
                    DType::f8_le(),
                    a,
                    lon_vals.len() as u64,
                )
            });
            (
                vec![lat_name, lon_name],
                vec![lat.len() as u64, lon.len() as u64],
            )
        }
        Grid::Reduced { .. } => {
            let total = grid.points();
            let chunk = total.clamp(1, SPATIAL_CHUNK_ELEMS);
            // "values" is a dimension without a coordinate array.
            let (values, _) = coords.reserve("values", vec![tag, total]);
            for (base, latitude, units) in [
                ("latitude", true, "degrees_north"),
                ("longitude", false, "degrees_east"),
            ] {
                let g = grid.clone();
                let vname = values.clone();
                coords.add(base, vec![tag, total, latitude as u64], |name| {
                    let mut a = Map::new();
                    a.insert("units".into(), json!(units));
                    a.insert("standard_name".into(), json!(base));
                    a.insert("long_name".into(), json!(base));
                    Array {
                        name: name.to_string(),
                        dims: vec![vname],
                        shape: vec![total],
                        chunks: vec![chunk],
                        dtype: DType::f8_le(),
                        fill_value: FillValue::Null,
                        attrs: a,
                        source: Arc::new(ReducedCoordSource {
                            grid: g,
                            latitude,
                            chunk_len: chunk,
                            total,
                        }),
                    }
                });
            }
            (vec![values], vec![total])
        }
        Grid::Unknown { points, .. } => {
            let (values, _) = coords.reserve("values", vec![tag, *points]);
            (vec![values], vec![*points])
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sign_magnitude() {
        assert_eq!(sm32(&[0x80, 0, 0, 5]), -5);
        assert_eq!(sm32(&[0, 0, 0, 5]), 5);
        assert_eq!(sm8(0x81), -1);
    }

    #[test]
    fn gaussian_n1_and_symmetry() {
        // For N = 1 the two latitudes are +-asin(1/sqrt(3)).
        let lats = gaussian_latitudes(1);
        let expected = (1.0f64 / 3.0f64.sqrt()).asin().to_degrees();
        assert!((lats[0] - expected).abs() < 1e-12);
        assert!((lats[1] + expected).abs() < 1e-12);
        let lats = gaussian_latitudes(32);
        assert_eq!(lats.len(), 64);
        assert!(lats.windows(2).all(|w| w[0] > w[1]));
        assert!((lats[0] + lats[63]).abs() < 1e-12);
        // Known first latitude of the N32 Gaussian grid.
        assert!((lats[0] - 87.863_798_839_233_6).abs() < 1e-9);
    }

    #[test]
    fn linspace_endpoints() {
        let v = linspace(0.0, 359.0, 360);
        assert_eq!(v[0], 0.0);
        assert!((v[359] - 359.0).abs() < 1e-9);
    }
}
