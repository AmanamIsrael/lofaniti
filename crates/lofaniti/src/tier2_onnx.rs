//! Optional Tier 2 Contextual Multilingual Transformer via ONNX Runtime (`--features onnx`).

#[cfg(feature = "onnx")]
use std::path::Path;
#[cfg(feature = "onnx")]
use std::sync::Mutex;

#[cfg(feature = "onnx")]
pub struct Tier2Onnx {
    session: Mutex<ort::session::Session>,
    tokenizer: tokenizers::Tokenizer,
    max_len: usize,
}

#[cfg(feature = "onnx")]
impl Tier2Onnx {
    pub fn from_dir(model_dir: impl AsRef<Path>, intra_threads: usize) -> Result<Self, String> {
        let dir = model_dir.as_ref();
        let model_path = dir.join("model_int8.onnx");
        let tok_path = dir.join("tokenizer.json");

        let env = ort::init()
            .build()
            .map_err(|e| format!("ort env error: {e}"))?;
        let session = ort::session::Session::builder(&env)
            .map_err(|e| format!("ort builder error: {e}"))?
            .with_intra_threads(intra_threads)
            .map_err(|e| format!("ort threads error: {e}"))?
            .commit_from_file(&model_path)
            .map_err(|e| format!("load onnx model {:?}: {e}", model_path))?;

        let mut tokenizer = tokenizers::Tokenizer::from_file(&tok_path)
            .map_err(|e| format!("load tokenizer {:?}: {e}", tok_path))?;
        tokenizer.with_padding(None);

        Ok(Self {
            session: Mutex::new(session),
            tokenizer,
            max_len: 160,
        })
    }

    /// Run INT8 DistilBERT on already-normalized UTF-8 text and return toxicity probability `0.0..=1.0`.
    pub fn score_normalized(&self, norm_text: &str) -> Result<f32, String> {
        let enc = self
            .tokenizer
            .encode(norm_text, true)
            .map_err(|e| format!("tokenize error: {e}"))?;
        let raw_ids = enc.get_ids();
        let len = raw_ids.len().min(self.max_len).max(1);
        let ids: Vec<i64> = raw_ids.iter().take(len).map(|&x| x as i64).collect();
        let mask: Vec<i64> = vec![1i64; ids.len()];

        let ids_arr = ort::value::Tensor::from_array(([1usize, ids.len()], ids))
            .map_err(|e| format!("ids tensor: {e}"))?;
        let mask_arr = ort::value::Tensor::from_array(([1usize, mask.len()], mask))
            .map_err(|e| format!("mask tensor: {e}"))?;

        let mut sess = self.session.lock().map_err(|_| "ort session mutex poisoned".to_string())?;
        let outputs = sess
            .run(ort::inputs!["input_ids" => ids_arr, "attention_mask" => mask_arr])
            .map_err(|e| format!("ort run: {e}"))?;
        let (_, logits) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("extract logits: {e}"))?;

        if logits.len() < 2 {
            return Err("unexpected logits shape".into());
        }
        let m = logits[0].max(logits[1]);
        let e0 = (logits[0] - m).exp();
        let e1 = (logits[1] - m).exp();
        Ok(e1 / (e0 + e1))
    }
}
