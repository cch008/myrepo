import backtrack_2, importlib, time
importlib.reload(backtrack_2)

if __name__ == '__main__':
    start_time = time.perf_counter()

    backtrack_data = backtrack_2.run_backtrack("AAPL", 1, 1, "2026-6-4")
    backtrack_data.to_csv("output_AAPL1_backtrack_2.csv", index=True)

    elapsed = time.perf_counter() - start_time
    print(f"Elapsed time: {elapsed/60:.2f} minutes")