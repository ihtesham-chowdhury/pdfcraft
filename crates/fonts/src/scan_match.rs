//! Local scan comparison. Only an installed, permitted face may be selected.
use crate::{embedding, source_shaping};
use skrifa::FontRef;
use std::sync::{Arc, OnceLock};
pub const W: usize = 192;
pub const H: usize = 32;
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct Face {
    pub name: String,
    pub serif: bool,
    pub bold: bool,
    pub italic: bool,
    pub size: f64,
    pub bytes: Arc<Vec<u8>>,
}
fn candidates() -> &'static [Face] {
    static FACES: OnceLock<Vec<Face>> = OnceLock::new();
    FACES.get_or_init(|| {
        let Some(dir) = std::env::var_os("WINDIR") else { return Vec::new() };
        let root = std::path::PathBuf::from(dir).join("Fonts");
        let mut result = Vec::new();
        for base in ["times", "arial", "calibri", "verdana", "tahoma", "cambria", "georgia", "kalpurush", "vrinda"] {
            for suffix in ["", "bd", "b", "i", "bi"] {
                let path = root.join(format!("{base}{suffix}.ttf"));
                if !path.metadata().is_ok_and(|m| m.is_file() && m.len() <= 4_194_304) {
                    continue;
                }
                let Ok(bytes) = std::fs::read(path) else { continue };
                if embedding::validate_local_edit_face(&bytes).is_err() {
                    continue;
                }
                let Ok((family, name)) = embedding::names(&bytes) else { continue };
                let key = embedding::face_key(&family);
                if !key.starts_with(base) {
                    continue;
                }
                result.push(Face {
                    name,
                    serif: matches!(base, "times" | "cambria" | "georgia"),
                    bold: suffix.starts_with('b'),
                    italic: suffix.ends_with('i'),
                    size: 0.,
                    bytes: Arc::new(bytes),
                });
            }
        }
        result
    })
}
fn prototype(bytes: &[u8], text: &str) -> Option<(Vec<bool>, [f64; 4])> {
    let face = FontRef::new(bytes).ok()?;
    let run = source_shaping::shape(bytes, text).ok()?;
    let mut bounds = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
    let mut edges = Vec::new();
    for glyph in run.glyphs {
        let outline = crate::script::bounded_outline(&face, glyph.id, 0.0).ok()?;
        for contour in outline.contours {
            let mut prev = *contour.last()?;
            for p in contour {
                let [x, y] = [p[0] + glyph.position[0], p[1] + glyph.position[1]];
                bounds = [bounds[0].min(x), bounds[1].min(y), bounds[2].max(x), bounds[3].max(y)];
                if p[1] != prev[1] {
                    edges.push((prev[0] + glyph.position[0], prev[1] + glyph.position[1], x, y));
                    if edges.len() > 12000 {
                        return None;
                    }
                }
                prev = p;
            }
        }
    }
    let [l, b, r, t] = bounds;
    if r <= l || t <= b {
        return None;
    }
    let mut pixels = Vec::with_capacity(W * H);
    let mut crossings = Vec::new();
    for row in 0..H {
        let y = b + (t - b) * (row as f64 + 0.5) / H as f64;
        crossings.clear();
        for &(x1, y1, x2, y2) in &edges {
            if (y1 > y) != (y2 > y) {
                crossings.push((x1 + (x2 - x1) * (y - y1) / (y2 - y1), if y1 < y2 { 1 } else { -1 }));
            }
        }
        crossings.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut winding = 0;
        let mut hits = crossings.iter().peekable();
        for col in 0..W {
            let x = l + (r - l) * (col as f64 + 0.5) / W as f64;
            while let Some((_, sign)) = hits.next_if(|hit| hit.0 <= x) {
                winding += sign;
            }
            pixels.push(winding != 0);
        }
    }
    Some((pixels, bounds))
}

pub fn bengali(text: &str, size: f64) -> Option<Face> {
    if text.len() > 8192 || !text.chars().any(|c| matches!(c as u32, 0x980..=0x9ff)) {
        return None;
    }
    let mut f = candidates().iter().find(|f| embedding::covers(&f.bytes, text))?.clone();
    f.size = size;
    Some(f)
}
pub fn compare(mask: &[bool], aspect: f64, height: f64, size: f64, text: &str) -> Option<Face> {
    if mask.len() != W * H || !(3..=128).contains(&text.len()) || !text.is_ascii() || !aspect.is_finite() || aspect <= 0. {
        return None;
    }
    let ink = mask.iter().filter(|p| **p).count();
    let mut winner = None;
    let mut best = 0.43;
    for f in candidates() {
        if matches!(f.name.to_ascii_lowercase().as_str(), "kalpurush" | "vrinda") || embedding::covers(&f.bytes, "ক") {
            continue;
        }
        let Some((pixels, [x, y, u, v])) = prototype(&f.bytes, text) else { continue };
        let overlap = mask.iter().zip(&pixels).filter(|(a, b)| **a && **b).count();
        let area = pixels.iter().filter(|p| **p).count();
        let ratio = (u - x) / (v - y) / aspect;
        let density = ink as f64 / (W * H) as f64;
        let weight_cost = if f.bold && density < 0.32 { 0.048 } else { 0. };
        let score = 2. * overlap as f64 / (ink + area).max(1) as f64 - 0.28 * ratio.ln().abs() - weight_cost - if f.italic { 0.035 } else { 0. };
        if score > best {
            let mut matched = f.clone();
            // OCR row boxes include whitespace. Prefer actual ink when both
            // measured dimensions support a smaller point size.
            let vertical = height / (v - y);
            let horizontal = height * aspect / (u - x);
            let fitted = if vertical < size * 0.78 && (0.85..=1.15).contains(&ratio) { (vertical + horizontal) * 0.5 } else { vertical };
            let lower = if (0.85..=1.15).contains(&ratio) { 0.60 } else { 0.78 };
            matched.size = if (size * lower..=size * 1.22).contains(&fitted) { (fitted * 4.).round() / 4. } else { size };
            winner = Some(matched);
            best = score;
        }
    }
    winner
}
