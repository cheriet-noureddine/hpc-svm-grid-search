import time

from svm import SVM


def grid_search(
    X_train,
    y_train,
    X_test,
    y_test,
    C_values,
    gamma_values,
    preprocess_time_s: float = 0.0,
):
    best_acc = 0.0
    best_params = None
    start = time.perf_counter()

    for C in C_values:
        for gamma in gamma_values:
            model = SVM(C=C, gamma=gamma)
            model.train(X_train, y_train)
            acc = model.accuracy(X_test, y_test)
            if acc > best_acc:
                best_acc = acc
                best_params = (C, gamma)

    grid_s = time.perf_counter() - start
    total_s = preprocess_time_s + grid_s

    with open("results/serial_results.txt", "w", encoding="utf-8") as f:
        f.write(f"Best Params: C={best_params[0]}, gamma={best_params[1]}\n")
        f.write(f"Accuracy: {best_acc:.4f}\n")
        f.write(f"Preprocess time (serial): {preprocess_time_s:.2f} seconds\n")
        f.write(f"Grid search time (serial): {grid_s:.2f} seconds\n")
        f.write(f"Total time: {total_s:.2f} seconds\n")

    print(f"Best Params: C={best_params[0]}, gamma={best_params[1]}")
    print(f"Accuracy: {best_acc:.4f}")
    print(f"Wrote results/serial_results.txt (preprocess {preprocess_time_s:.2f}s, grid {grid_s:.2f}s)")

    return best_params, best_acc, grid_s
