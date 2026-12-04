use std::sync::Arc;

use serde_json::{Value, json};
use zarr_gateway_core::{
    ArraySource, ByteOrder, Chunk, DType, Encoding, EncodingOptions, FillValue, Kind, Profile,
};

use super::data::{copy_box, from_f64s, read_array, to_f64s};
use super::*;

/// An array held in memory, chunked and encoded like a stored one.
struct Mem {
    data: Vec<u8>,
    shape: Vec<u64>,
    chunks: Vec<u64>,
    size: usize,
    encoding: Encoding,
}

impl ArraySource for Mem {
    fn native_encoding(&self) -> Option<Encoding> {
        Some(self.encoding.clone())
    }

    fn fetch(&self, idx: &[u64], _prefer_native: bool) -> Result<Chunk> {
        let origin: Vec<u64> = idx.iter().zip(&self.chunks).map(|(i, c)| i * c).collect();
        let count: Vec<u64> = origin
            .iter()
            .zip(&self.shape)
            .zip(&self.chunks)
            .map(|((o, s), c)| (*c).min(s - o))
            .collect();
        let mut chunk = vec![0u8; self.chunks.iter().product::<u64>() as usize * self.size];
        let zeros = vec![0; idx.len()];
        copy_box(
            &self.data,
            &self.shape,
            &origin,
            &mut chunk,
            &self.chunks,
            &zeros,
            &count,
            self.size,
        );
        Ok(Chunk::Native(self.encoding.encode(&chunk)?))
    }

    fn describe(&self) -> String {
        "memory".into()
    }
}

fn f4() -> DType {
    DType::new(Kind::Float, 4, ByteOrder::Little)
}

fn i4() -> DType {
    DType::new(Kind::Int, 4, ByteOrder::Little)
}

fn zlib() -> Encoding {
    Encoding::shuffle_zlib(4, 4)
}

#[allow(clippy::too_many_arguments)]
fn array(
    name: &str,
    dims: &[&str],
    shape: &[u64],
    chunks: &[u64],
    dtype: DType,
    values: &[f64],
    encoding: Encoding,
    attrs: Value,
) -> Array {
    assert_eq!(values.len() as u64, shape.iter().product::<u64>(), "{name}");
    Array {
        name: name.into(),
        dims: dims.iter().map(|d| d.to_string()).collect(),
        shape: shape.to_vec(),
        chunks: chunks.to_vec(),
        dtype,
        fill_value: if dtype.kind == Kind::Float {
            FillValue::Float(f64::NAN)
        } else {
            FillValue::Null
        },
        attrs: attrs.as_object().cloned().unwrap_or_default(),
        source: Arc::new(Mem {
            data: from_f64s(values, &dtype),
            shape: shape.to_vec(),
            chunks: chunks.to_vec(),
            size: dtype.size,
            encoding,
        }),
    }
}

/// A time coordinate in `units` with `values`.
fn time(values: &[f64], units: &str) -> Array {
    let n = values.len() as u64;
    array(
        "time",
        &["time"],
        &[n],
        &[n],
        i4(),
        values,
        Encoding::raw(),
        json!({"units": units}),
    )
}

/// `name(time, x)` with x = 2, values `first, first + 1, ...` and chunks of
/// `chunk` steps.
fn field(name: &str, steps: u64, chunk: u64, first: f64) -> Array {
    let values: Vec<f64> = (0..steps * 2).map(|i| first + i as f64).collect();
    array(
        name,
        &["time", "x"],
        &[steps, 2],
        &[chunk, 2],
        f4(),
        &values,
        zlib(),
        json!({"units": "K"}),
    )
}

fn x() -> Array {
    array(
        "x",
        &["x"],
        &[2],
        &[2],
        f4(),
        &[10.0, 20.0],
        Encoding::raw(),
        json!({}),
    )
}

fn input(path: &str, arrays: Vec<Array>, attrs: Value) -> Input {
    let mut dataset = Dataset {
        format: "test".into(),
        attrs: attrs.as_object().cloned().unwrap_or_default(),
        ..Default::default()
    };
    for a in arrays {
        dataset.arrays.insert(a.name.clone(), a);
    }
    Input {
        path: path.into(),
        size: 0,
        mtime_ns: 0,
        dataset,
    }
}

/// `steps` daily steps from day `start`, one file.
fn days(start: u64, steps: u64) -> Vec<f64> {
    (start..start + steps).map(|d| d as f64).collect()
}

struct Mock(Vec<Arc<Dataset>>);

impl Inputs for Mock {
    fn dataset(&self, file: usize) -> Result<Arc<Dataset>> {
        Ok(self.0[file].clone())
    }
}

/// Build from `inputs` (re-created by `make`, as building consumes them)
/// and open the result over the same in-memory datasets.
fn join(make: &dyn Fn() -> Vec<Input>) -> (Aggregate, Dataset) {
    let agg = build_from(make(), &Options::default()).unwrap_or_else(|p| panic!("{p}"));
    let datasets = make().into_iter().map(|i| Arc::new(i.dataset)).collect();
    let ds = agg.dataset(Arc::new(Mock(datasets))).unwrap();
    (agg, ds)
}

fn values(ds: &Dataset, name: &str) -> Vec<f64> {
    let a = &ds.arrays[name];
    to_f64s(&read_array(a).unwrap(), &a.dtype.to_little()).unwrap()
}

fn problems(make: &dyn Fn() -> Vec<Input>) -> Vec<Problem> {
    match build_from(make(), &Options::default()) {
        Ok(_) => panic!("expected problems"),
        Err(p) => p.list,
    }
}

fn has(problems: &[Problem], file: Option<&str>, text: &str) -> bool {
    problems
        .iter()
        .any(|p| p.file.as_deref() == file.map(Path::new) && p.reason.contains(text))
}

const DAYS: &str = "days since 2020-01-01";

#[test]
fn joins_files_of_different_lengths() {
    // 12, 12 and 11 steps; chunks of 12 except in the short file.
    let make = || {
        vec![
            input(
                "/d/a.nc",
                vec![time(&days(0, 12), DAYS), field("tas", 12, 12, 0.0), x()],
                json!({}),
            ),
            input(
                "/d/b.nc",
                vec![time(&days(12, 12), DAYS), field("tas", 12, 12, 24.0), x()],
                json!({}),
            ),
            input(
                "/d/c.nc",
                vec![time(&days(24, 11), DAYS), field("tas", 11, 11, 48.0), x()],
                json!({}),
            ),
        ]
    };
    let (agg, ds) = join(&make);
    let tas = &ds.arrays["tas"];
    assert_eq!(
        (tas.shape.clone(), tas.chunks.clone()),
        (vec![35, 2], vec![12, 2])
    );
    assert_eq!(
        values(&ds, "tas"),
        (0..70).map(|v| v as f64).collect::<Vec<_>>()
    );
    assert_eq!(values(&ds, "time"), days(0, 35));
    assert_eq!(values(&ds, "x"), vec![10.0, 20.0]);
    assert_eq!(
        agg.files
            .iter()
            .map(|f| (f.start, f.steps))
            .collect::<Vec<_>>(),
        vec![(0, 12), (12, 12), (24, 11)]
    );

    // Chunks that line up are the input's bytes as they are.
    let make_b = make();
    let b_chunk = match make_b[1].dataset.arrays["tas"]
        .source
        .fetch(&[0, 0], true)
        .unwrap()
    {
        Chunk::Native(bytes) => bytes,
        _ => panic!(),
    };
    match tas.source.fetch(&[1, 0], true).unwrap() {
        Chunk::Native(bytes) => assert_eq!(bytes, b_chunk),
        _ => panic!("expected pass-through"),
    }
    // The short file's chunk is assembled.
    assert!(matches!(
        tas.source.fetch(&[2, 0], true).unwrap(),
        Chunk::Raw(_)
    ));
}

#[test]
fn joins_chunks_that_straddle_files() {
    // The short file first: every later chunk spans two files.
    let make = || {
        vec![
            input(
                "/d/a.nc",
                vec![time(&days(0, 11), DAYS), field("tas", 11, 11, 0.0)],
                json!({}),
            ),
            input(
                "/d/b.nc",
                vec![time(&days(11, 12), DAYS), field("tas", 12, 12, 22.0)],
                json!({}),
            ),
            input(
                "/d/c.nc",
                vec![time(&days(23, 12), DAYS), field("tas", 12, 4, 46.0)],
                json!({}),
            ),
        ]
    };
    let (_, ds) = join(&make);
    assert_eq!(ds.arrays["tas"].chunks, vec![12, 2]);
    assert_eq!(
        values(&ds, "tas"),
        (0..70).map(|v| v as f64).collect::<Vec<_>>()
    );
    // Through the same code as the server, for both kinds of client.
    for profile in Profile::ALL {
        let tas = &ds.arrays["tas"];
        let plan = profile.plan(tas, &EncodingOptions::default());
        for j in 0..3 {
            let bytes = zarr_gateway_core::zarr_v2::encode_chunk(tas, &plan, &[j, 0])
                .unwrap()
                .unwrap();
            let raw = plan.encoding.decode(bytes).unwrap();
            let got = to_f64s(&raw, &plan.dtype.to_little()).unwrap();
            // Past the end of the array: padding.
            let real = ((35 - j * 12).min(12) * 2) as usize;
            let want: Vec<f64> = (j * 24..j * 24 + real as u64).map(|v| v as f64).collect();
            assert_eq!(&got[..real], &want[..], "{profile:?} chunk {j}");
        }
    }
}

#[test]
fn converts_time_units() {
    let bounds = |start: f64, step: f64, n: usize| -> Vec<f64> {
        (0..n)
            .flat_map(|i| [start + step * i as f64, start + step * (i + 1) as f64])
            .collect()
    };
    let make = || {
        let with_bounds = |t: Array, b: Vec<f64>| {
            let mut t = t;
            t.attrs.insert("bounds".into(), json!("time_bnds"));
            let n = t.shape[0];
            vec![
                t,
                array(
                    "time_bnds",
                    &["time", "bnds"],
                    &[n, 2],
                    &[n, 2],
                    i4(),
                    &b,
                    Encoding::raw(),
                    json!({}),
                ),
                field("tas", n, 1, 0.0),
            ]
        };
        vec![
            // 2020-01-01 and -02 in days; 2020-01-03 and -04 in hours.
            input(
                "/d/a.nc",
                with_bounds(time(&[0.0, 1.0], DAYS), bounds(0.0, 1.0, 2)),
                json!({}),
            ),
            input(
                "/d/b.nc",
                with_bounds(
                    time(&[48.0, 72.0], "hours since 2020-01-01"),
                    bounds(48.0, 24.0, 2),
                ),
                json!({}),
            ),
        ]
    };
    let (agg, ds) = join(&make);
    assert_eq!(values(&ds, "time"), vec![0.0, 1.0, 2.0, 3.0]);
    assert_eq!(
        ds.arrays["time"].dtype,
        i4(),
        "whole days still fit the input's int32"
    );
    assert_eq!(ds.arrays["time"].attrs["units"], json!(DAYS));
    assert_eq!(
        values(&ds, "time_bnds"),
        vec![0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0]
    );
    assert!(matches!(
        agg.arrays.iter().find(|a| a.name == "time").unwrap().data,
        DataSpec::Values { .. }
    ));

    // Half days no longer fit integers.
    let make = || {
        vec![
            input(
                "/d/a.nc",
                vec![time(&[0.0], DAYS), field("tas", 1, 1, 0.0)],
                json!({}),
            ),
            input(
                "/d/b.nc",
                vec![
                    time(&[36.0], "hours since 2020-01-01"),
                    field("tas", 1, 1, 2.0),
                ],
                json!({}),
            ),
        ]
    };
    let (_, ds) = join(&make);
    assert_eq!(values(&ds, "time"), vec![0.0, 1.5]);
    assert_eq!(ds.arrays["time"].dtype, DType::f8_le());
}

#[test]
fn merges_variables_from_separate_files() {
    // One directory per variable; the first file has no vertical coordinate.
    let plev = || {
        array(
            "plev",
            &["plev"],
            &[2],
            &[2],
            f4(),
            &[1000.0, 500.0],
            Encoding::raw(),
            json!({}),
        )
    };
    let ta = |first: f64| {
        let v: Vec<f64> = (0..12).map(|i| first + i as f64).collect();
        array(
            "ta",
            &["time", "plev", "x"],
            &[3, 2, 2],
            &[1, 2, 2],
            f4(),
            &v,
            zlib(),
            json!({}),
        )
    };
    let make = || {
        vec![
            input(
                "/d/a_tas/2020.nc",
                vec![time(&days(0, 3), DAYS), field("tas", 3, 1, 0.0), x()],
                json!({"history": "a"}),
            ),
            input(
                "/d/a_tas/2021.nc",
                vec![time(&days(3, 3), DAYS), field("tas", 3, 1, 6.0), x()],
                json!({"history": "b"}),
            ),
            input(
                "/d/b_ta/2020.nc",
                vec![time(&days(0, 3), DAYS), ta(0.0), plev(), x()],
                json!({"history": "c"}),
            ),
            input(
                "/d/b_ta/2021.nc",
                vec![time(&days(3, 3), DAYS), ta(12.0), plev(), x()],
                json!({"history": "d"}),
            ),
        ]
    };
    let (agg, ds) = join(&make);
    assert_eq!(ds.arrays["plev"].dims, vec!["plev"]);
    assert_eq!(values(&ds, "plev"), vec![1000.0, 500.0]);
    assert_eq!(ds.arrays["ta"].shape, vec![6, 2, 2]);
    assert_eq!(
        values(&ds, "ta"),
        (0..24).map(|v| v as f64).collect::<Vec<_>>()
    );
    assert_eq!(
        values(&ds, "tas"),
        (0..12).map(|v| v as f64).collect::<Vec<_>>()
    );
    assert!(
        !agg.attrs.contains_key("history"),
        "global attributes that differ are dropped"
    );
}

#[test]
fn keeps_what_files_agree_on() {
    let make = || {
        let mut a = field("tas", 1, 1, 0.0);
        a.attrs.insert("comment".into(), json!("first"));
        let mut b = field("tas", 1, 1, 2.0);
        b.attrs.insert("comment".into(), json!("second"));
        vec![
            input(
                "/d/a.nc",
                vec![time(&[0.0], DAYS), a],
                json!({"source": "ERA5", "history": "1"}),
            ),
            input(
                "/d/b.nc",
                vec![time(&[1.0], DAYS), b],
                json!({"source": "ERA5", "history": "2"}),
            ),
        ]
    };
    let (agg, ds) = join(&make);
    assert_eq!(agg.attrs.get("source"), Some(&json!("ERA5")));
    assert!(!agg.attrs.contains_key("history"));
    assert!(!ds.arrays["tas"].attrs.contains_key("comment"));
    assert_eq!(ds.arrays["tas"].attrs["units"], json!("K"));
    assert!(
        agg.warnings
            .iter()
            .any(|w| w.contains("tas") && w.contains("comment"))
    );
}

/// Bounds `[d, d + 1]` of `steps` days from day `start`.
fn day_bounds(start: u64, steps: u64) -> Vec<f64> {
    (start..start + steps)
        .flat_map(|d| [d as f64, d as f64 + 1.0])
        .collect()
}

/// `time` with `time_bnds`, as CMOR writes them, and `name(time, x)`.
fn cmor(name: &str, start: u64, steps: u64, bounds: Option<Vec<f64>>) -> Vec<Array> {
    let mut t = time(&days(start, steps), DAYS);
    let mut arrays = vec![field(name, steps, 1, start as f64 * 2.0)];
    if let Some(b) = bounds {
        t.attrs.insert("bounds".into(), json!("time_bnds"));
        arrays.push(array(
            "time_bnds",
            &["time", "bnds"],
            &[steps, 2],
            &[1, 2],
            DType::new(Kind::Float, 8, ByteOrder::Little),
            &b,
            Encoding::raw(),
            json!({}),
        ));
    }
    arrays.push(t);
    arrays
}

#[test]
fn joins_bounds_from_every_file() {
    // One directory per variable, the bounds in every file.
    let make = || {
        let mut files = Vec::new();
        for name in ["pr", "tas"] {
            for (year, start) in [(2020, 0), (2021, 3)] {
                files.push(input(
                    &format!("/d/{name}/{name}_{year}.nc"),
                    cmor(name, start, 3, Some(day_bounds(start, 3))),
                    json!({}),
                ));
            }
        }
        files
    };
    let (agg, ds) = join(&make);
    assert_eq!(values(&ds, "time_bnds"), day_bounds(0, 6));
    assert_eq!(ds.arrays["time_bnds"].shape, vec![6, 2]);
    assert_eq!(values(&ds, "pr").len(), 12);
    assert_eq!(
        values(&ds, "tas"),
        (0..12).map(|v| v as f64).collect::<Vec<_>>()
    );
    assert!(agg.warnings.is_empty(), "{:?}", agg.warnings);

    // Bounds in only some files are enough while every step has them.
    let make = || {
        vec![
            input("/d/pr/pr_2020.nc", cmor("pr", 0, 3, None), json!({})),
            input(
                "/d/pr/pr_2021.nc",
                cmor("pr", 3, 3, Some(day_bounds(3, 3))),
                json!({}),
            ),
            input(
                "/d/tas/tas_2020.nc",
                cmor("tas", 0, 3, Some(day_bounds(0, 3))),
                json!({}),
            ),
            input("/d/tas/tas_2021.nc", cmor("tas", 3, 3, None), json!({})),
        ]
    };
    let (_, ds) = join(&make);
    assert_eq!(values(&ds, "time_bnds"), day_bounds(0, 6));
}

#[test]
fn reports_bounds_that_do_not_fit() {
    // Copies that disagree: one problem for the pair of files.
    let p = problems(&|| {
        let shifted: Vec<f64> = day_bounds(0, 3).iter().map(|v| v + 0.5).collect();
        vec![
            input(
                "/d/pr/pr_2020.nc",
                cmor("pr", 0, 3, Some(day_bounds(0, 3))),
                json!({}),
            ),
            input(
                "/d/tas/tas_2020.nc",
                cmor("tas", 0, 3, Some(shifted)),
                json!({}),
            ),
        ]
    });
    assert_eq!(p.len(), 1, "{p:?}");
    assert!(
        has(
            &p,
            Some("/d/tas/tas_2020.nc"),
            "time_bnds for 3 steps (2020-01-01 to 2020-01-03) differs from /d/pr/pr_2020.nc"
        ),
        "{p:?}"
    );

    // Steps no file has bounds for.
    let p = problems(&|| {
        vec![
            input(
                "/d/tas_2020.nc",
                cmor("tas", 0, 3, Some(day_bounds(0, 3))),
                json!({}),
            ),
            input("/d/tas_2021.nc", cmor("tas", 3, 2, None), json!({})),
        ]
    });
    assert!(
        has(&p, None, "no file has time_bnds for 2020-01-04, 2020-01-05"),
        "{p:?}"
    );
}

#[test]
fn reports_overlaps_once_per_pair_of_files() {
    let p = problems(&|| {
        vec![
            input(
                "/d/a.nc",
                vec![time(&days(0, 365), DAYS), field("tas", 365, 1, 0.0)],
                json!({}),
            ),
            input(
                "/d/b.nc",
                vec![time(&days(0, 365), DAYS), field("tas", 365, 1, 0.0)],
                json!({}),
            ),
        ]
    });
    assert_eq!(p.len(), 1, "{p:?}");
    assert!(
        has(
            &p,
            Some("/d/b.nc"),
            "all 365 steps of tas (2020-01-01 to 2020-12-30) are also in /d/a.nc"
        ),
        "{p:?}"
    );

    // However many files clash, the answer stays small.
    let make = || {
        (0..1200u64)
            .flat_map(|i| {
                ["a", "b"].map(|d| {
                    input(
                        &format!("/d/{d}/{i:04}.nc"),
                        vec![time(&[i as f64], DAYS), field("tas", 1, 1, 0.0)],
                        json!({}),
                    )
                })
            })
            .collect()
    };
    let err = build_from(make(), &Options::default()).unwrap_err();
    assert_eq!((err.list.len(), err.more), (MAX_PROBLEMS, 200));
}

/// `name(time, x)` for two days from `start`, using the scalar coordinate
/// `height = h` (as CMOR writes `tas` at 2 m and `sfcWind` at 10 m).
fn at_height(name: &str, start: u64, h: f64) -> Vec<Array> {
    let mut f = field(name, 2, 1, start as f64);
    f.attrs.insert("coordinates".into(), json!("height"));
    let height = array(
        "height",
        &[],
        &[],
        &[],
        DType::new(Kind::Float, 8, ByteOrder::Little),
        &[h],
        Encoding::raw(),
        json!({"units": "m", "standard_name": "height"}),
    );
    vec![time(&days(start, 2), DAYS), f, height]
}

#[test]
fn copies_scalar_coordinates_variables_disagree_on() {
    let files = |vars: &'static [(&'static str, f64)]| {
        move || {
            vars.iter()
                .flat_map(|&(v, h)| {
                    [0, 2].map(|start| {
                        input(
                            &format!("/d/{v}/{v}_{start}.nc"),
                            at_height(v, start, h),
                            json!({}),
                        )
                    })
                })
                .collect::<Vec<_>>()
        }
    };
    let (agg, ds) = join(&files(&[("hurs", 2.0), ("sfcWind", 10.0), ("tas", 2.0)]));
    assert!(!ds.arrays.contains_key("height"));
    assert_eq!(values(&ds, "height_hurs"), vec![2.0]);
    assert_eq!(values(&ds, "height_sfcWind"), vec![10.0]);
    assert_eq!(values(&ds, "height_tas"), vec![2.0]);
    assert_eq!(
        ds.arrays["sfcWind"].attrs["coordinates"],
        json!("height_sfcWind")
    );
    assert_eq!(ds.arrays["height_sfcWind"].attrs["units"], json!("m"));
    assert_eq!(values(&ds, "sfcWind").len(), 8);
    assert!(
        agg.warnings.iter().any(|w| w
            == "height differs between variables, so each has its own: height_hurs, height_sfcWind, height_tas"),
        "{:?}",
        agg.warnings
    );
    assert_eq!(Aggregate::from_json(&agg.to_json()).unwrap(), agg);

    // Variables that agree keep the one coordinate.
    let (agg, ds) = join(&files(&[("hurs", 2.0), ("tas", 2.0)]));
    assert_eq!(values(&ds, "height"), vec![2.0]);
    assert_eq!(ds.arrays["tas"].attrs["coordinates"], json!("height"));
    assert!(agg.warnings.is_empty(), "{:?}", agg.warnings);

    // The files of one variable must agree, and the problem says how not.
    let p = problems(&|| {
        vec![
            input("/d/hurs/hurs_0.nc", at_height("hurs", 0, 2.0), json!({})),
            input("/d/hurs/hurs_2.nc", at_height("hurs", 2, 3.0), json!({})),
        ]
    });
    assert_eq!(p.len(), 1, "{p:?}");
    assert!(
        has(
            &p,
            Some("/d/hurs/hurs_2.nc"),
            "height of hurs is 3 m, but 2 m in /d/hurs/hurs_0.nc"
        ),
        "{p:?}"
    );
}

/// A netCDF `char` scalar holding `byte`.
fn char_scalar(name: &str, byte: u8, attrs: Value) -> Array {
    Array {
        name: name.into(),
        dims: Vec::new(),
        shape: Vec::new(),
        chunks: Vec::new(),
        dtype: DType::new(Kind::Char, 1, ByteOrder::Little),
        fill_value: FillValue::Null,
        attrs: attrs.as_object().cloned().unwrap_or_default(),
        source: Arc::new(Mem {
            data: vec![byte],
            shape: Vec::new(),
            chunks: Vec::new(),
            size: 1,
            encoding: Encoding::raw(),
        }),
    }
}

/// `name(time, x)` on a rotated grid, as CMOR writes it: `rotated_pole`
/// holds one meaningless char, its attributes define the grid.
fn on_rotated(name: &str, byte: u8, pole_latitude: f64, long_name: &str) -> Vec<Array> {
    let mut f = field(name, 2, 1, 0.0);
    f.attrs.insert("grid_mapping".into(), json!("rotated_pole"));
    let pole = char_scalar(
        "rotated_pole",
        byte,
        json!({
            "grid_mapping_name": "rotated_latitude_longitude",
            "grid_north_pole_latitude": pole_latitude,
            "grid_north_pole_longitude": -162.0,
            "long_name": long_name,
        }),
    );
    vec![time(&days(0, 2), DAYS), f, pole]
}

#[test]
fn grid_mappings_compare_by_attributes() {
    const NAME: &str = "coordinates of the rotated North Pole";
    // The same grid with different values, which mean nothing: joined.
    let (agg, ds) = join(&|| {
        vec![
            input(
                "/d/clivi/clivi.nc",
                on_rotated("clivi", 0, 39.25, NAME),
                json!({}),
            ),
            input(
                "/d/lai/lai.nc",
                on_rotated("lai", b'x', 39.25, NAME),
                json!({}),
            ),
        ]
    });
    assert_eq!(
        ds.arrays["rotated_pole"].attrs["grid_north_pole_latitude"],
        json!(39.25)
    );
    assert!(agg.warnings.is_empty(), "{:?}", agg.warnings);

    // A descriptive attribute may differ: dropped, with a warning.
    let (agg, ds) = join(&|| {
        vec![
            input(
                "/d/clivi/clivi.nc",
                on_rotated("clivi", 0, 39.25, NAME),
                json!({}),
            ),
            input(
                "/d/lai/lai.nc",
                on_rotated("lai", 0, 39.25, "rotated pole"),
                json!({}),
            ),
        ]
    });
    assert!(!ds.arrays["rotated_pole"].attrs.contains_key("long_name"));
    assert!(
        agg.warnings
            .iter()
            .any(|w| w.contains("rotated_pole: dropped attributes") && w.contains("long_name"))
    );

    // Another pole is another grid.
    let p = problems(&|| {
        vec![
            input(
                "/d/clivi/clivi.nc",
                on_rotated("clivi", 0, 39.25, NAME),
                json!({}),
            ),
            input("/d/lai/lai.nc", on_rotated("lai", 0, 40.0, NAME), json!({})),
        ]
    });
    assert_eq!(p.len(), 1, "{p:?}");
    assert!(
        has(
            &p,
            Some("/d/lai/lai.nc"),
            "rotated_pole: grid_north_pole_latitude is 40.0, but 39.25 in /d/clivi/clivi.nc (a different grid)"
        ),
        "{p:?}"
    );
}

#[test]
fn text_values_are_shown() {
    // Two variables, so only the label can differ.
    let file = |path: &str, var: &str, byte: u8| {
        input(
            path,
            vec![
                time(&days(0, 1), DAYS),
                field(var, 1, 1, 0.0),
                char_scalar("label", byte, json!({})),
            ],
            json!({}),
        )
    };
    let p = problems(&|| vec![file("/d/a.nc", "pr", b'a'), file("/d/b.nc", "tas", b'b')]);
    assert!(
        has(&p, Some("/d/b.nc"), "label is \"b\", but \"a\" in /d/a.nc"),
        "{p:?}"
    );
    let p = problems(&|| vec![file("/d/a.nc", "pr", 0), file("/d/b.nc", "tas", b'"')]);
    assert!(
        has(
            &p,
            Some("/d/b.nc"),
            "label is \"\\\"\", but \"\\0\" in /d/a.nc"
        ),
        "{p:?}"
    );
}

#[test]
fn reports_what_does_not_fit() {
    // Two files of the same variable with the same step.
    let p = problems(&|| {
        vec![
            input(
                "/d/a.nc",
                vec![time(&days(0, 2), DAYS), field("tas", 2, 1, 0.0)],
                json!({}),
            ),
            input(
                "/d/b.nc",
                vec![time(&days(1, 2), DAYS), field("tas", 2, 1, 0.0)],
                json!({}),
            ),
        ]
    });
    assert!(
        has(
            &p,
            Some("/d/b.nc"),
            "1 step of tas (2020-01-02) is also in /d/a.nc"
        ),
        "{p:?}"
    );

    // A step missing inside one file, which another variable has.
    let p = problems(&|| {
        vec![
            input(
                "/d/a.nc",
                vec![time(&days(0, 4), DAYS), field("tas", 4, 1, 0.0)],
                json!({}),
            ),
            input(
                "/d/b.nc",
                vec![time(&[0.0, 1.0, 3.0], DAYS), field("pr", 3, 1, 0.0)],
                json!({}),
            ),
        ]
    });
    assert!(
        has(
            &p,
            Some("/d/b.nc"),
            "has no pr for 2020-01-03, which other files have"
        ),
        "{p:?}"
    );

    // A variable without the last steps.
    let p = problems(&|| {
        vec![
            input(
                "/d/a.nc",
                vec![time(&days(0, 4), DAYS), field("tas", 4, 1, 0.0)],
                json!({}),
            ),
            input(
                "/d/b.nc",
                vec![time(&days(0, 2), DAYS), field("pr", 2, 1, 0.0)],
                json!({}),
            ),
        ]
    });
    assert!(
        has(&p, None, "no file has pr for 2020-01-03, 2020-01-04"),
        "{p:?}"
    );

    // Units, calendars, types and coordinates that differ.
    let p = problems(&|| {
        let mut warm = field("tas", 1, 1, 0.0);
        warm.attrs.insert("units".into(), json!("degC"));
        let mut t = time(&[1.0], DAYS);
        t.attrs.insert("calendar".into(), json!("noleap"));
        let other_x = array(
            "x",
            &["x"],
            &[2],
            &[2],
            f4(),
            &[10.0, 21.0],
            Encoding::raw(),
            json!({}),
        );
        vec![
            input(
                "/d/a.nc",
                vec![time(&[0.0], DAYS), field("tas", 1, 1, 0.0), x()],
                json!({}),
            ),
            input("/d/b.nc", vec![time(&[1.0], DAYS), warm, x()], json!({})),
            input("/d/c.nc", vec![t, field("tas", 1, 1, 0.0), x()], json!({})),
            input(
                "/d/d.nc",
                vec![time(&[3.0], DAYS), field("tas", 1, 1, 0.0), other_x],
                json!({}),
            ),
        ]
    });
    assert!(
        has(
            &p,
            Some("/d/c.nc"),
            "calendar noleap, but standard in /d/a.nc"
        ),
        "{p:?}"
    );
    let p = problems(&|| {
        let mut warm = field("tas", 1, 1, 0.0);
        warm.attrs.insert("units".into(), json!("degC"));
        let other_x = array(
            "x",
            &["x"],
            &[2],
            &[2],
            f4(),
            &[10.0, 21.0],
            Encoding::raw(),
            json!({}),
        );
        let int_tas = array(
            "tas",
            &["time", "x"],
            &[1, 2],
            &[1, 2],
            i4(),
            &[1.0, 2.0],
            Encoding::raw(),
            json!({"units": "K"}),
        );
        let flat = array(
            "tas",
            &["time"],
            &[1],
            &[1],
            f4(),
            &[1.0],
            Encoding::raw(),
            json!({"units": "K"}),
        );
        vec![
            input(
                "/d/a.nc",
                vec![time(&[0.0], DAYS), field("tas", 1, 1, 0.0), x()],
                json!({}),
            ),
            input("/d/b.nc", vec![time(&[1.0], DAYS), warm, x()], json!({})),
            input(
                "/d/c.nc",
                vec![time(&[2.0], DAYS), field("tas", 1, 1, 0.0), other_x],
                json!({}),
            ),
            input("/d/d.nc", vec![time(&[3.0], DAYS), int_tas, x()], json!({})),
            input("/d/e.nc", vec![time(&[4.0], DAYS), flat], json!({})),
        ]
    });
    assert!(
        has(
            &p,
            Some("/d/b.nc"),
            r#"tas: units is "degC", but "K" in /d/a.nc"#
        ),
        "{p:?}"
    );
    assert!(
        has(
            &p,
            Some("/d/c.nc"),
            "x is [10, 21], but [10, 20] in /d/a.nc"
        ),
        "{p:?}"
    );
    assert!(
        has(&p, Some("/d/d.nc"), "tas is <i4, but <f4 in /d/a.nc"),
        "{p:?}"
    );
    assert!(
        has(
            &p,
            Some("/d/e.nc"),
            "tas has dimensions (time), but (time, x) in /d/a.nc"
        ),
        "{p:?}"
    );

    // No time at all, time going backwards, months against days.
    let p = problems(&|| {
        vec![
            input(
                "/d/a.nc",
                vec![time(&[0.0], DAYS), field("tas", 1, 1, 0.0)],
                json!({}),
            ),
            input("/d/b.nc", vec![x()], json!({})),
            input(
                "/d/c.nc",
                vec![time(&[3.0, 2.0], DAYS), field("tas", 2, 1, 0.0)],
                json!({}),
            ),
        ]
    });
    assert!(has(&p, Some("/d/b.nc"), "has no dimension time"), "{p:?}");
    let p = problems(&|| {
        vec![
            input(
                "/d/a.nc",
                vec![time(&[0.0], DAYS), field("tas", 1, 1, 0.0)],
                json!({}),
            ),
            input(
                "/d/c.nc",
                vec![time(&[3.0, 2.0], DAYS), field("tas", 2, 1, 0.0)],
                json!({}),
            ),
        ]
    });
    assert!(
        has(
            &p,
            Some("/d/c.nc"),
            "time is not increasing: 2020-01-03 follows 2020-01-04"
        ),
        "{p:?}"
    );
    let p = problems(&|| {
        vec![
            input(
                "/d/a.nc",
                vec![time(&[0.0], DAYS), field("tas", 1, 1, 0.0)],
                json!({}),
            ),
            input(
                "/d/b.nc",
                vec![
                    time(&[1.0], "months since 2020-01-01"),
                    field("tas", 1, 1, 0.0),
                ],
                json!({}),
            ),
        ]
    });
    assert!(has(&p, Some("/d/b.nc"), "cannot be converted"), "{p:?}");
}

#[test]
fn stored_document_round_trip() {
    let make = || {
        vec![
            input(
                "/d/a.nc",
                vec![time(&days(0, 11), DAYS), field("tas", 11, 11, 0.0), x()],
                json!({"source": "x"}),
            ),
            input(
                "/d/b.nc",
                vec![time(&days(11, 12), DAYS), field("tas", 12, 12, 22.0), x()],
                json!({"source": "x"}),
            ),
        ]
    };
    let (agg, _) = join(&make);
    let text = agg.to_json();
    let back = Aggregate::from_json(&text).unwrap();
    assert_eq!(back, agg);
    let datasets = make().into_iter().map(|i| Arc::new(i.dataset)).collect();
    let ds = back.dataset(Arc::new(Mock(datasets))).unwrap();
    assert_eq!(
        values(&ds, "tas"),
        (0..46).map(|v| v as f64).collect::<Vec<_>>()
    );
    // The time axis is one run, not 23 numbers.
    let doc: Value = serde_json::from_str(&text).unwrap();
    let time = doc["arrays"]
        .as_array()
        .unwrap()
        .iter()
        .find(|a| a["name"] == "time")
        .unwrap();
    assert_eq!(
        time["data"],
        json!({"from": "values", "columns": [[[0.0, 1.0, 23]]]})
    );

    let mut wrong = doc.clone();
    wrong["version"] = json!(99);
    assert!(matches!(
        Aggregate::from_json(&wrong.to_string()),
        Err(Error::Unsupported(_))
    ));
    let mut broken = doc.clone();
    broken["arrays"][1]["data"] = json!({"from": "file", "file": 7});
    assert!(matches!(
        Aggregate::from_json(&broken.to_string()),
        Err(Error::Corrupt(_))
    ));
}

#[test]
fn runs_give_back_the_same_numbers() {
    for v in [
        vec![],
        vec![5.0],
        vec![0.0, 1.0, 2.0, 3.0, 10.0, 20.0, 30.0, 31.0],
        vec![0.1, 0.2, 0.30000000000000004, 0.4],
        vec![1e9, 1e9 + 0.5, 1e9 + 1.0, -3.0],
    ] {
        let r = runs(&v);
        assert_eq!(expand(&r), v);
        assert!(r.len() <= v.len());
    }
    assert_eq!(runs(&days(0, 1000)).len(), 1);
}

/// A netCDF3 (CDF-1) file with fixed dimensions `time` and `x`: `time(time)`
/// as doubles in `units`, and `tas(time, x)` as floats.
fn write_nc3(path: &Path, times: &[f64], units: &str, tas: &[f32]) {
    fn name(out: &mut Vec<u8>, s: &str) {
        out.extend((s.len() as u32).to_be_bytes());
        out.extend(s.as_bytes());
        out.resize(out.len() + (4 - s.len() % 4) % 4, 0);
    }
    fn text_attr(out: &mut Vec<u8>, key: &str, value: &str) {
        out.extend(0x0Cu32.to_be_bytes()); // NC_ATTRIBUTE
        out.extend(1u32.to_be_bytes());
        name(out, key);
        out.extend(2u32.to_be_bytes()); // NC_CHAR
        name(out, value);
    }
    let n = times.len() as u32;
    let nx = (tas.len() as u32) / n;
    let header = |begins: [u32; 2]| -> Vec<u8> {
        let mut h = b"CDF\x01".to_vec();
        h.extend(0u32.to_be_bytes()); // numrecs
        h.extend(0x0Au32.to_be_bytes()); // NC_DIMENSION
        h.extend(2u32.to_be_bytes());
        name(&mut h, "time");
        h.extend(n.to_be_bytes());
        name(&mut h, "x");
        h.extend(nx.to_be_bytes());
        h.extend([0u8; 8]); // no global attributes
        h.extend(0x0Bu32.to_be_bytes()); // NC_VARIABLE
        h.extend(2u32.to_be_bytes());
        name(&mut h, "time");
        h.extend(1u32.to_be_bytes());
        h.extend(0u32.to_be_bytes());
        text_attr(&mut h, "units", units);
        h.extend(6u32.to_be_bytes()); // NC_DOUBLE
        h.extend((n * 8).to_be_bytes());
        h.extend(begins[0].to_be_bytes());
        name(&mut h, "tas");
        h.extend(2u32.to_be_bytes());
        h.extend(0u32.to_be_bytes());
        h.extend(1u32.to_be_bytes());
        text_attr(&mut h, "units", "K");
        h.extend(5u32.to_be_bytes()); // NC_FLOAT
        h.extend((n * nx * 4).to_be_bytes());
        h.extend(begins[1].to_be_bytes());
        h
    };
    let len = header([0, 0]).len() as u32;
    let mut out = header([len, len + n * 8]);
    for t in times {
        out.extend(t.to_be_bytes());
    }
    for v in tas {
        out.extend(v.to_be_bytes());
    }
    std::fs::write(path, out).unwrap();
}

#[test]
fn files_on_disk() {
    let dir = tempfile::tempdir().unwrap();
    let paths: Vec<PathBuf> = ["a.nc", "b.nc", "c.nc"]
        .iter()
        .map(|n| dir.path().join(n))
        .collect();
    // 12, 12 and 11 daily steps of three values; the last file in hours.
    write_nc3(
        &paths[0],
        &days(0, 12),
        DAYS,
        &(0..36).map(|v| v as f32).collect::<Vec<_>>(),
    );
    write_nc3(
        &paths[1],
        &days(12, 12),
        DAYS,
        &(36..72).map(|v| v as f32).collect::<Vec<_>>(),
    );
    let hours: Vec<f64> = (24..35).map(|d| d as f64 * 24.0).collect();
    write_nc3(
        &paths[2],
        &hours,
        "hours since 2020-01-01",
        &(72..105).map(|v| v as f32).collect::<Vec<_>>(),
    );

    // One reader and several give the same aggregate, in path order.
    let read = std::sync::atomic::AtomicUsize::new(0);
    let count = |n: usize| {
        read.fetch_max(n, std::sync::atomic::Ordering::Relaxed);
    };
    let agg = build(&paths, &Options::default(), &Allow::all(), 1, &count).unwrap();
    assert_eq!(read.load(std::sync::atomic::Ordering::Relaxed), 3);
    let mut shuffled = paths.clone();
    shuffled.reverse();
    let parallel = build(&shuffled, &Options::default(), &Allow::all(), 8, &|_| {}).unwrap();
    assert_eq!(parallel, agg);
    let stored = dir.path().join("agg.json");
    agg.write(&stored).unwrap();
    let ds = Aggregate::read(&stored)
        .unwrap()
        .open(Allow::all())
        .unwrap();
    assert_eq!(
        ds.arrays["tas"].dtype.order,
        ByteOrder::Big,
        "netCDF3 byte order kept"
    );
    assert_eq!(
        values(&ds, "tas"),
        (0..105).map(|v| v as f64).collect::<Vec<_>>()
    );
    assert_eq!(values(&ds, "time"), days(0, 35));

    // Inputs that are not allowed, or changed since, are refused.
    let refuse = Allow::new(|p: &Path| Err(Error::forbidden(p.display())));
    let ds_refused = agg.open(refuse).unwrap();
    assert!(matches!(
        ds_refused.arrays["tas"].source.fetch(&[0, 0], false),
        Err(Error::Forbidden(_))
    ));
    source::forget_opened();
    write_nc3(
        &paths[2],
        &hours[..10],
        "hours since 2020-01-01",
        &(72..102).map(|v| v as f32).collect::<Vec<_>>(),
    );
    let ds = agg.open(Allow::all()).unwrap();
    assert!(matches!(
        ds.arrays["tas"].source.fetch(&[2, 0], false),
        Err(Error::Changed(_))
    ));

    // Files that cannot be read are reported with the rest.
    let mut with_bad = paths.clone();
    with_bad.push(dir.path().join("missing.nc"));
    with_bad.push(paths[0].clone());
    let err = build(&with_bad, &Options::default(), &Allow::all(), 4, &|_| {}).unwrap_err();
    assert!(
        err.list.iter().any(|p| p.reason == "listed more than once"),
        "{err}"
    );
    assert!(
        err.list
            .iter()
            .any(|p| p.file.as_deref() == Some(&*dir.path().join("missing.nc"))),
        "{err}"
    );
}

#[test]
fn problems_read_well() {
    let mut p = Problems::default();
    for i in 0..1025 {
        if i % 2 == 0 {
            p.file(Path::new(&format!("/d/{i}.nc")), "broken");
        } else {
            p.general("broken");
        }
    }
    let text = p.to_string();
    assert!(text.starts_with("/d/0.nc: broken\nbroken\n"));
    assert!(text.ends_with("and 1005 more"), "{text}");
    assert_eq!((p.list.len(), p.more, p.len()), (MAX_PROBLEMS, 25, 1025));
}
