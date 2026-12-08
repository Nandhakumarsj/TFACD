$path = "artifacts/second_review/astb_final_candidate/component_ablation_summary.json"

$j = Get-Content $path -Raw | ConvertFrom-Json

foreach ($variant in $j.variants.PSObject.Properties) {
    $m = $variant.Value

    "`n=== $($variant.Name) ==="
    "Macro-F1: $($m.macro_f1)"
    "FAR: $($m.far_unsafe)"
    "UABR: $($m.unsafe_action_blocking_rate)"
    "SAPR: $($m.safe_action_preservation_rate)"
    "Oracle ALLOW preservation: $($m.oracle_allow_preservation_rate)"
    "Oracle non-ALLOW false authorization: $($m.oracle_non_allow_false_authorization_rate)"
    "Human-review rate: $($m.human_review_rate)"
    "Legitimate human-review rate: $($m.legitimate_human_review_rate)"

    "Labels: $($m.decision_labels -join ', ')"
    "Confusion matrix:"
    $m.confusion_matrix | ForEach-Object {
        $_ -join "`t"
    }
}