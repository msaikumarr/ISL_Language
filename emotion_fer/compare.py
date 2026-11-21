"""Print the comparison table and write results/best.json (used by predict.py)."""
import json
import config as C


def main():
    R = {m: json.loads((C.RESULT_DIR / f"{m}.json").read_text())
         for m in C.EXPERIMENTS if (C.RESULT_DIR / f"{m}.json").exists()}
    if not R:
        raise SystemExit("No results yet - run train.py first.")
    names = list(R)
    w = 14
    print("\n" + "Metric".ljust(22) + "".join(n.rjust(w) for n in names))
    print("-" * (22 + w * len(names)))
    print("Best val acc (Public)".ljust(22) + "".join(f"{R[n]['best_val_acc']*100:{w-1}.2f}%" for n in names))
    print("PrivateTest acc".ljust(22) + "".join(f"{R[n]['test']['accuracy']*100:{w-1}.2f}%" for n in names))
    print("PrivateTest macro-F1".ljust(22) + "".join(f"{R[n]['test']['macro_f1']*100:{w-1}.2f}%" for n in names))
    print("Per-class F1 (%)")
    for c in C.CLASSES:
        print(("  " + c).ljust(22) + "".join(f"{R[n]['test']['per_class_f1'][c]*100:{w-1}.1f} " for n in names))
    print("Disgust predicted / true on PrivateTest")
    print("".ljust(22) + "".join(
        f"{R[n]['test']['pred_counts']['Disgust']}/{R[n]['test']['true_counts']['Disgust']}".rjust(w) for n in names))

    # Pick on macro-F1 (accuracy alone hides over/under-predicted rare classes), tie-break on accuracy.
    best = max(names, key=lambda n: (round(R[n]["test"]["macro_f1"], 4), R[n]["test"]["accuracy"]))
    print(f"\nBest model: {best}  ({R[best]['desc']})")
    print("NOTE: FER2013 and FER+ accuracies are NOT directly comparable - they are scored against\n"
          "different labels (FER+ re-labels FER2013 by majority vote of 10 crowd-workers and removes\n"
          "ambiguous / non-face rows, so its test set is cleaner and the task easier). The ranking\n"
          "above mixes the two, so read it as 'best model to deploy', not a like-for-like benchmark.\n"
          "Choosing among models using PrivateTest is also a mild optimistic bias.")
    (C.RESULT_DIR / "best.json").write_text(json.dumps({"best": best}))


if __name__ == "__main__":
    main()
