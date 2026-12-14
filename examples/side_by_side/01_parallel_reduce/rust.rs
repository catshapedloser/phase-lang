use std::thread;

pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    let n = a.len();
    if n < 4096 {
        return a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
    }
    let threads = thread::available_parallelism().map(|p| p.get()).unwrap_or(4);
    let chunk = (n + threads - 1) / threads;
    thread::scope(|s| {
        let handles: Vec<_> = a
            .chunks(chunk)
            .zip(b.chunks(chunk))
            .map(|(ca, cb)| {
                s.spawn(move || ca.iter().zip(cb.iter()).map(|(x, y)| x * y).sum::<f64>())
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).sum()
    })
}

pub fn norm2(a: &[f64]) -> f64 {
    dot(a, a)
}
