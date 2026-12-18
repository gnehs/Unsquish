use mlx_rs::Dtype;
use relayvsr::checkpoint::Checkpoint;
use relayvsr::flash::model::FlashModel;
use relayvsr::pipeline::Upscaler;
use relayvsr::wan::model::WanModel;

fn psnr(a: &[u8], b: &[u8]) -> f64 {
    let mse = a.iter().zip(b).map(|(x, y)| { let d = *x as f64 - *y as f64; d * d }).sum::<f64>() / a.len() as f64;
    if mse == 0.0 { f64::INFINITY } else { 10.0 * (255.0f64 * 255.0 / mse).log10() }
}

fn main() -> relayvsr::error::Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let (mode, raw, w, h) = (&a[0], &a[1], a[2].parse::<usize>().unwrap(), a[3].parse::<usize>().unwrap());
    let dir = std::path::Path::new("inference/weights");
    let wan = WanModel::load(&mut Checkpoint::open(dir.join("wan.safetensors"))?)?;
    let flash = FlashModel::load(&mut Checkpoint::open(dir.join("flash.safetensors"))?, Dtype::Bfloat16)?;
    let input: Vec<Vec<u8>> = std::fs::read(raw).unwrap().chunks_exact(w * h * 3).map(|c| c.to_vec()).collect();
    let run = |frames: &[Vec<u8>], reuse: bool| -> relayvsr::error::Result<Vec<Vec<u8>>> {
        let mut out = vec![];
        Upscaler::new(&wan, &flash, h, w, 42)?.reuse_still(reuse).run(frames.iter().cloned().map(Ok), |_, _, rgb| { out.push(rgb); Ok(()) })?;
        Ok(out)
    };
    let fmt = |v: Vec<f64>| v.iter().map(|x| format!("{x:.1}")).collect::<Vec<_>>().join(" ");
    match mode.as_str() {
        "shift" => {
            // Same frames, keyframes one frame later: how much does window alignment alone move the motion part?
            let full = run(&input, false)?;
            let shifted = run(&input[1..], false)?;
            println!("full[t] vs shifted-by-1[t], t>=64: {}", fmt((64..full.len()).map(|t| psnr(&full[t], &shifted[t - 1])).collect()));
        }
        "gt" => {
            let gt = std::fs::read(&a[4]).unwrap();
            for reuse in [false, true] {
                let out = run(&input, reuse)?;
                println!("reuse={reuse} vs ground truth: {}", fmt(out.iter().map(|o| psnr(o, &gt[..o.len()])).collect()));
            }
        }
        _ => unreachable!(),
    }
    Ok(())
}
