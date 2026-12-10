.PHONY: setup test verify evidence study2 benchmark

setup:
	julia --project=. -e 'using Pkg; Pkg.instantiate()'
	julia --project=trajectory -e 'using Pkg; Pkg.instantiate()'
	julia --project=research -e 'using Pkg; Pkg.instantiate()'
	julia --project=viz -e 'using Pkg; Pkg.instantiate()'
	julia --project=benchmarks -e 'using Pkg; Pkg.instantiate()'
	python3 -m pip install -e './representation[test]'

test:
	julia --project=. -e 'using Pkg; Pkg.test()'
	julia --project=trajectory trajectory/test/runtests.jl
	julia --project=research research/test/runtests.jl
	python3 -m pytest representation/tests

verify: test
	git diff --check
	python3 -m compileall -q representation/src representation/tests

evidence:
	julia --project=viz experiments/the_bastards_evolved.jl

study2:
	julia --project=research research/study2.jl

benchmark:
	julia --project=benchmarks benchmarks/step_world.jl
