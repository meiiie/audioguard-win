//! Offline throughput check. stdin = triples of 120 little-endian PCM floats.
//! stdout = acceptance flag, elapsed nanoseconds, candidate PCM per triple.
use audio_core::{
    guarded::{Window, propose},
    playout::OVERLAP,
};
use std::{
    io::{self, Read, Write},
    time::Instant,
};

fn main() -> io::Result<()> {
    let mut stream = io::stdin().lock();
    let mut output = io::BufWriter::new(io::stdout().lock());
    loop {
        let mut bytes = [0u8; 3 * OVERLAP * 4];
        if stream.read(&mut bytes[..1])? == 0 {
            break;
        }
        stream.read_exact(&mut bytes[1..])?;
        let mut it = bytes
            .chunks_exact(4)
            .map(|x| f32::from_le_bytes(x.try_into().unwrap()));
        let [a, b, z]: [Window; 3] =
            std::array::from_fn(|_| std::array::from_fn(|_| it.next().unwrap()));
        if !a.iter().chain(&b).chain(&z).all(|x| x.is_finite()) {
            return Err(io::Error::other("Nonfinite overlap"));
        }
        let start = Instant::now();
        let (proposal, ok) = std::hint::black_box(propose(&a, &b, &z));
        let ns = start.elapsed().as_nanos() as u64;
        output.write_all(&[u8::from(ok)])?;
        output.write_all(&ns.to_le_bytes())?;
        for sample in proposal {
            output.write_all(&sample.to_le_bytes())?;
        }
    }
    output.flush()
}
