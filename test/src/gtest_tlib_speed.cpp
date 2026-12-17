/*
 * Speed regression test of the parallel loop against the sequential BLAS call.
 *
 * The test is compiled with the other tests but runs only where TLIB_SPEED_TEST=1 is set, on a host without foreign load:
 *
 *   TLIB_SPEED_TEST=1 ./bin/main --gtest_filter='SpeedRegression.*'     (or: make -C test speed)
 *
 * It compares the ratio of two times on the same host, never an absolute time.
 */

#include <tlib/ttv.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

using namespace tlib::ttv;

namespace
{

template<class run_t>
double best_seconds(run_t&& run, int repetitions)
{
	auto best = 1e300;
	for(auto i = 0; i < repetitions; ++i){
		auto const start = std::chrono::steady_clock::now();
		run();
		auto const stop  = std::chrono::steady_clock::now();
		best = std::min(best, std::chrono::duration<double>(stop - start).count());
	}
	return best;
}

}

// par_loop on all cores must beat seq_blas on a tensor that does not fit into the caches: ratio = time(seq_blas) / time(par_loop)
TEST(SpeedRegression, ParLoopFasterThanSeqBlas)
{
	if(auto const e = std::getenv("TLIB_SPEED_TEST"); !e || std::string(e) != "1")
		GTEST_SKIP() << "set TLIB_SPEED_TEST=1 to run the speed regression test on a quiet host";

	auto const cores = detail::get_number_cores();
	if(cores < 4u)
		GTEST_SKIP() << "the ratio bound needs at least 4 cores";

	// 160^3 doubles = 33 MB, the contraction of the middle mode loops over the outer mode
	auto const na  = std::vector<std::size_t>{160,160,160}, pia = std::vector<std::size_t>{1,2,3};
	auto const q   = 2ul;
	auto const nb  = std::vector<std::size_t>{na[q-1]};
	auto const pic = detail::generate_output_layout(pia,q);
	auto const nc  = detail::generate_output_shape(na,q);
	auto const wa  = detail::generate_strides(na,pia), wc = detail::generate_strides(nc,pic);
	auto a = std::vector<double>(160ul*160ul*160ul, 1.0), b = std::vector<double>(160, 1.0), c = std::vector<double>(160ul*160ul, 0.0);

	auto const run = [&](auto ep){
		ttv(ep, slicing_policy::subtensor, fusion_policy::all, q, std::size_t{3}, a.data(), na.data(), wa.data(), pia.data(), b.data(), nb.data(), c.data(), nc.data(), wc.data(), pic.data());
	};
	run(execution_policy::par_loop);   // warm-up of the thread pool and the pages of c
	run(execution_policy::seq_blas);

	auto const t_seq = best_seconds([&]{ run(execution_policy::seq_blas); }, 9);
	auto const t_par = best_seconds([&]{ run(execution_policy::par_loop); }, 9);
	auto const ratio = t_seq / t_par;
	std::cout << "cores = " << cores << ", seq_blas " << t_seq*1e3 << " ms, par_loop " << t_par*1e3 << " ms, ratio " << ratio << std::endl;

	// the loop over the outer mode scales with the cores until the memory bandwidth limits it; 1.5 leaves a wide margin
	EXPECT_GT(ratio, 1.5);
	for(auto x : c) ASSERT_DOUBLE_EQ(x, 160.0);
}
