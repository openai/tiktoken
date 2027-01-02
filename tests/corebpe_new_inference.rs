use std::collections::HashMap;

use tiktoken::{CoreBPE, Rank};

#[test]
fn corebpe_new_is_callable_without_type_annotations() {
    let encoder: HashMap<Vec<u8>, Rank> = (0u16..=255).map(|b| (vec![b as u8], b as Rank)).collect();
    let specials: HashMap<String, Rank> = HashMap::from_iter([("<|endoftext|>".to_string(), 256)]);

    let bpe = CoreBPE::new(encoder, specials, r"'s|'t|\s+|\S+").expect("encoder should build");

    assert_eq!(bpe.encode_ordinary("ab").len(), 2);
}
