//! Tie order for the Windows fa3 inference client. No model or game state.
#[repr(C)]
pub struct Candidate {
    index: u32,
    utility: f32,
    points: f32,
}

/// Caller supplies an exclusive contiguous array of count initialized entries.
#[no_mangle]
pub unsafe extern "C" fn rank_candidates(rows: *mut Candidate, count: usize) {
    if count < 2 || rows.is_null() {return;}
    let list = unsafe {std::slice::from_raw_parts_mut(rows, count)};
    list.sort_unstable_by(|x,y| y.utility.total_cmp(&x.utility).then(y.points.total_cmp(&x.points)));
}
