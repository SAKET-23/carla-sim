.PHONY: native test lint ros-test litesim-bench report repro-check carla-bench showcase
CARLA_NEEDED = @test -n "$$CARLA_ROOT" || { echo "needs a CARLA server on the pod: set CARLA_ROOT"; exit 1; }

native:
	uv run python -c "from hybrid_av.mpc import native; print(native.build())"
test:
	CI=1 uv run pytest -q -m "not slow and not gpu"
lint:
	uv run ruff check . && uv run ruff format --check .
ros-test:
	bash infra/dev/run_ros_tests.sh
litesim-bench:
	uv run python scripts/run_final_bench.py --backend litesim --matrix configs/eval/final_matrix.yaml --out results/final/litesim --workers $$(sysctl -n hw.ncpu 2>/dev/null || nproc) --final
report:
	uv run python scripts/make_final_report.py --litesim results/final/litesim --carla results/final/carla --out results/final/report
repro-check:
	uv run python scripts/check_repro.py all
carla-bench:
	$(CARLA_NEEDED)
	python scripts/run_final_bench.py --backend carla --matrix configs/eval/final_matrix.yaml --out results/final/carla --workers 3 --final
showcase:
	$(CARLA_NEEDED)
	python scripts/make_showcase.py --run $(RUN) --out $(OUT) --gif
