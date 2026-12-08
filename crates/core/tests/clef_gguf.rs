use ampweave_core::gguf::{
    Archive,
    clef::{Contract, Layout, SystemOne},
};
use serde_json::json;
use std::{env, path::PathBuf};

#[test]
#[ignore = "requires the local Clef and RLCD GGUF checkpoints"]
fn installed_clef_packs_compile_the_reference_systemone_prompt() {
    for (key, contract, first, last) in [
        ("AMPWEAVE_CLEF_GGUF", Contract::Clef, 333, 1024),
        ("AMPWEAVE_RLCD_GGUF", Contract::SourceHatRlcd, 349, 1040),
    ] {
        let archive = Archive::open(&PathBuf::from(env::var_os(key).unwrap())).unwrap();
        let layout = Layout::read(&archive).unwrap();
        assert_eq!(layout.contract, contract);
        assert_eq!(layout.text.max_position_embeddings, 262144);
        assert_eq!(
            (
                layout.routing_layers,
                layout.joint_layers,
                layout.head_width
            ),
            (2, 4, 1024)
        );
        let api = SystemOne::load(&archive, &layout).unwrap();
        for (i, count) in [(0, first), (5, last)] {
            let ticket = "My card was charged twice for one order. Please refund the duplicate.";
            let notes = "All prior charges were correct. ".repeat(i * 23);
            let state = if contract == Contract::SourceHatRlcd {
                json!({
                    "context": format!("{} {ticket}", 12000 + i),
                    "evidence": if i > 0 { vec![notes] } else { vec![] },
                })
            } else {
                json!({"account": 12000 + i, "notes": notes, "ticket": ticket})
            };
            let fixture = json!({
                "state": state,
                "questions": {
                    "route": {"type":"choice", "instructions":"Which team should handle this ticket?",
                        "criteria":{"hardware":"Broken equipment or parts.",
                            "billing":"Incorrect payments and refunds.", "shipping":"Missing or late deliveries."}},
                    "repeat": {"type":"noul", "instructions":"Was there a duplicate charge?",
                        "criteria":{"false":"One charge.", "true":"Two charges for one order."}},
                    "severity": {"type":"score", "instructions":"What is the degree of impact?",
                        "criteria":["No impact","Small impact","Large impact"]},
                }
            });
            let request = api.prepare(&fixture, count).unwrap();
            assert_eq!(request.tokens.len(), count);
            assert_eq!((request.questions.len(), request.options.len()), (3, 8));
            assert!(api.prepare(&fixture, count - 1).is_err());
        }
    }
}
