use phase_ast::{ItemBody, Program};
use phase_graph::{
    ast_to_graph, decode_binary, decode_json, encode_binary, encode_json, graph_to_ast,
};
use phase_lexer::tokenize;
use phase_parser::parse_program;

#[test]
fn test_v25a_re_attrs_roundtrip_json_and_phir() {
    let src = r#"
#repr(C)
#packed
#orig_addr(0x140008000)
#orig_sym("GameEntity_t")
pub struct GameEntity {
    #offset(0)
    id: u32,
    #offset(16)
    hp: f32,
}

#orig_addr(0x140001230)
#orig_sym("sub_140001230")
pub fn decode_pkt(buf: &[u8]) -> u32 {
    let x: u32 = load_le32(buf, 0usize)
    bswap32(rotl32(wrapping_add(x, 1u32), 7u32))
}
"#;
    let toks = tokenize(0, src).expect("tokenize");
    let prog = parse_program(&toks).expect("parse");

    let g = ast_to_graph(&prog);
    let json = encode_json(&g).expect("to json");
    let g_from_json = decode_json(&json).expect("from json");
    let prog_from_json = graph_to_ast(&g_from_json).expect("graph_to_ast json");

    let phir = encode_binary(&g).expect("encode phir");
    let g_from_phir = decode_binary(&phir).expect("decode phir");
    let prog_from_phir = graph_to_ast(&g_from_phir).expect("graph_to_ast phir");

    let check_prog = |p: &Program, label: &str| {
        assert_eq!(p.items.len(), 2, "{label}: expected 2 items");
        let s_item = &p.items[0];
        let s_attr_names: Vec<&str> = s_item.attrs.iter().map(|a| a.name.as_str()).collect();
        assert_eq!(
            s_attr_names,
            vec!["repr", "packed", "orig_addr", "orig_sym"],
            "{label}: struct attrs mismatch"
        );
        if let ItemBody::Struct(sd) = &s_item.body {
            assert_eq!(sd.fields.len(), 2);
            assert_eq!(sd.fields[0].attrs.len(), 1);
            assert_eq!(sd.fields[0].attrs[0].name, "offset");
            assert_eq!(sd.fields[1].attrs.len(), 1);
            assert_eq!(sd.fields[1].attrs[0].name, "offset");
        } else {
            panic!("{label}: expected struct");
        }
        let fn_item = &p.items[1];
        let fn_attr_names: Vec<&str> = fn_item.attrs.iter().map(|a| a.name.as_str()).collect();
        assert_eq!(
            fn_attr_names,
            vec!["orig_addr", "orig_sym"],
            "{label}: fn attrs mismatch"
        );
    };
    check_prog(&prog, "original");
    check_prog(&prog_from_json, "json roundtrip");
    check_prog(&prog_from_phir, "phir roundtrip");
}
