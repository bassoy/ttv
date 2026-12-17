/*
 *   Copyright (C) 2019 Cem Bassoy (cem.bassoy@gmail.com)
 *
 *   This program is free software: you can redistribute it and/or modify
 *   it under the terms of the GNU Lesser General Public License as published by
 *   the Free Software Foundation, either version 3 of the License, or
 *   (at your option) any later version.
 *
 *   This program is distributed in the hope that it will be useful,
 *   but WITHOUT ANY WARRANTY; without even the implied warranty of
 *   MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 *   GNU General Public License for more details.
 *
 *   You should have received a copy of the GNU General Public License
 *   along with this program.  If not, see <http://www.gnu.org/licenses/>.
*/

#include <tlib/ttv.h>
#include <gtest/gtest.h>
#include "gtest_aux.h"
#include "ttv_reference.h"
#include <random>

#include <set>
#include <string>
#include <vector>
#include <numeric>

using namespace tlib::ttv;



// Runs one policy on a problem and compares C with the naive loop. C starts as NaN, so every path must overwrite it.
template<class value_type, class execution_policy, class slicing_policy, class fusion_policy, class ... extra_t>
inline void run_policy(execution_policy ep, slicing_policy sp, fusion_policy fp, tlib::gtest::ttv_problem<value_type>& pr, extra_t ... extra)
{
	if constexpr (sizeof...(extra) == 0)
		ttv(ep,sp,fp,  pr.q,pr.p,  pr.a(), pr.na.data(), pr.wa.data(), pr.pia.data(), pr.b.data(), pr.nb.data(), pr.c(), pr.nc.data(), pr.wc.data(), pr.pic.data());
	else
		detail::ttv(ep,sp,fp,  unsigned(pr.q),unsigned(pr.p), extra...,  pr.a(), pr.na.data(), pr.wa.data(), pr.pia.data(), pr.b.data(), pr.nb.data(), pr.c(), pr.nc.data(), pr.wc.data(), pr.pic.data());
	tlib::gtest::expect_matches_reference(pr);
}

// every shape, every layout, every mode; each mode of A and C is once complete and once cut
template<class value_type, class execution_policy, class slicing_policy, class fusion_policy, unsigned rank, class ... extra_t>
inline void check_shapes(std::vector<std::vector<std::size_t>> const& shapes, std::mt19937& rng, extra_t ... extra)
{
	auto const layouts = tlib::gtest::generate_permutations<std::size_t,rank> ();
	for(auto const& na : shapes)
		for(auto const& pia : layouts)
			for(auto q = 1ul; q <= rank; ++q)
				for(auto cut : {false, true}){
					auto pr = tlib::gtest::make_problem<value_type>(q, na, pia, cut, rng);
					SCOPED_TRACE("q=" + std::to_string(q) + " cut=" + std::to_string(cut));
					run_policy(execution_policy(), slicing_policy(), fusion_policy(), pr, extra...);
				}
}

// extra arguments are passed to detail::ttv after the order p, e.g. the number of loop threads
template<class value_type, class size_type, class execution_policy, class slicing_policy, class fusion_policy, unsigned rank, class ... extra_t>
inline void check_tensor_times_vector(const size_type init, const size_type steps, extra_t ... extra)
{
	auto shapes = tlib::gtest::generate_shapes<size_type,rank> (std::vector<size_type>(rank,init), std::vector<size_type>(rank,steps));
	auto rng = std::mt19937(rank*7919u + unsigned(init) + unsigned(steps));
	check_shapes<value_type,execution_policy,slicing_policy,fusion_policy,rank>(shapes, rng, extra...);
}

// extents that reach the blocks of 32 rows of the own parallel kernels, a full block and a rest
inline std::vector<std::vector<std::size_t>> large_shapes(unsigned rank)
{
	if(rank == 2u) return {{33,2},{2,33},{64,3},{3,65},{40,40}};
	if(rank == 3u) return {{33,2,3},{2,34,3},{3,2,65},{33,5,7},{4,40,5},{9,9,9}};
	return {{33,2,3,2},{2,3,34,2},{3,2,2,40},{5,4,3,33}};
}

template<class value_type, class execution_policy, class slicing_policy, class fusion_policy, class ... extra_t>
inline void check_large(extra_t ... extra)
{
	auto rng = std::mt19937(99u);
	check_shapes<value_type,execution_policy,slicing_policy,fusion_policy,2u>(large_shapes(2u), rng, extra...);
	check_shapes<value_type,execution_policy,slicing_policy,fusion_policy,3u>(large_shapes(3u), rng, extra...);
	check_shapes<value_type,execution_policy,slicing_policy,fusion_policy,4u>(large_shapes(4u), rng, extra...);
}

// order 1: C is one element
template<class value_type, class execution_policy, class slicing_policy, class fusion_policy, class ... extra_t>
inline void check_order_one(extra_t ... extra)
{
	auto rng = std::mt19937(5u);
	for(auto n : {1ul, 2ul, 7ul, 33ul, 100ul}){
		auto pr = tlib::gtest::make_problem<value_type>(1ul, {n}, {1ul}, false, rng);
		run_policy(execution_policy(), slicing_policy(), fusion_policy(), pr, extra...);
	}
}

// the configurations of plan and execute
template<class value_type>
inline std::vector<detail::config> all_configs()
{
	auto const cores = detail::get_number_cores();
	auto configs = std::vector<detail::config>{
		{1u, 1u, detail::schedule::sequential},
		{1u, cores, detail::schedule::sequential},
		{cores, 1u, detail::schedule::loop},
		{cores, 1u, detail::schedule::loop, false},
		{cores, 1u, detail::schedule::taskloop},
		{cores, 1u, detail::schedule::task}};
	if(cores >= 2u){
		configs.push_back({cores/2u, 2u, detail::schedule::loop});
		// fewer threads than cores on the first cores
		configs.push_back({1u, cores/2u, detail::schedule::sequential, true, detail::placement::compact});
		configs.push_back({cores/2u, 1u, detail::schedule::loop, true, detail::placement::compact});
		configs.push_back({1u, 1u, detail::schedule::sequential, true, detail::placement::compact});
	}
	if(cores >= 4u)
		configs.push_back({cores/4u, 2u, detail::schedule::loop, true, detail::placement::compact});
	return configs;
}

// runs every valid number of fused modes with both kernels and every configuration through plan and execute and checks C
template<class value_type, unsigned rank>
inline void check_fused_modes(const std::size_t init, const std::size_t steps)
{
	auto const shapes  = tlib::gtest::generate_shapes<std::size_t,rank> (std::vector<std::size_t>(rank,init),std::vector<std::size_t>(rank,steps));
	auto const layouts = tlib::gtest::generate_permutations<std::size_t,rank> ();
	auto const configs = all_configs<value_type>();
	auto rng = std::mt19937(rank);

	for(auto const& na : shapes)
		for(auto const& pia : layouts)
			for(auto q = 1ul; q <= rank; ++q)
				for(auto cut : {false, true}){
					auto const qh = detail::inverse_mode(pia.begin(),pia.end(),q);
					// complete modes fuse up to qh-1, a cut one only the first mode
					auto const max_fused = detail::is_case<8>(rank,q,pia.data()) ? (cut ? 1u : unsigned(qh-1)) : 1u;
					for(auto k : {detail::kernel::blas, detail::kernel::own})
					for(auto fused = 0u; fused <= max_fused; ++fused)
					for(auto const& cf : configs){
						auto pr = tlib::gtest::make_problem<value_type>(q, na, pia, cut, rng);
						auto const pl = detail::plan(fused, k, unsigned(q), rank, pr.na.data(), pr.wa.data(), pr.pia.data(), pr.nb.data(), pr.nc.data(), pr.wc.data(), pr.pic.data());
						detail::execute(pl, cf, pr.a(), pr.b.data(), pr.c());
						SCOPED_TRACE("q=" + std::to_string(q) + " cut=" + std::to_string(cut) + " fused=" + std::to_string(fused) + " loop=" + std::to_string(cf.loop_threads) + " blas=" + std::to_string(cf.blas_threads));
						tlib::gtest::expect_matches_reference(pr);
					}
				}
}

TEST(TensorTimesVector, EveryNumberOfFusedModes)
{
	check_fused_modes<double,3u>(2u,3);
	check_fused_modes<double,4u>(2u,2);
	check_fused_modes<float ,3u>(2u,2);
	check_fused_modes<double,5u>(2u,1);
}

TEST(TensorTimesVector, FusedModesGiveCallsAndRows)
{
	// na = (4,3,5,2), m = 3, first-order layout: mh = 3, so 1 and 2 fused modes are valid
	auto const na  = std::vector<std::size_t>{4,3,5,2}, pia = std::vector<std::size_t>{1,2,3,4};
	auto const nb  = std::vector<std::size_t>{5};
	auto const pic = detail::generate_output_layout(pia,3ul), nc = detail::generate_output_shape(na,3ul);
	auto const wa  = detail::generate_strides(na,pia), wc = detail::generate_strides(nc,pic);
	auto const plan = [&](unsigned fused){ return detail::plan(fused, detail::kernel::blas, 3u, 4u, na.data(), wa.data(), pia.data(), nb.data(), nc.data(), wc.data(), pic.data()); };
	EXPECT_EQ(plan(1u).calls(), 6u);
	EXPECT_EQ(plan(1u).rows(), 4u);
	EXPECT_EQ(plan(2u).calls(), 2u);
	EXPECT_EQ(plan(2u).rows(), 12u);
	EXPECT_EQ(plan(0u).calls(), plan(2u).calls());
	EXPECT_THROW(plan(3u), std::runtime_error);
}

TEST(TensorTimesVector, CutModesStopTheFusion)
{
	// A is the subtensor (4,3,5,2) of the buffer (6,3,5,2), so mode 1 is cut and modes 1 and 2 cannot fuse
	auto const na  = std::vector<std::size_t>{4,3,5,2}, pia = std::vector<std::size_t>{1,2,3,4};
	auto const nb  = std::vector<std::size_t>{5};
	auto const pic = detail::generate_output_layout(pia,3ul), nc = detail::generate_output_shape(na,3ul);
	auto const wa  = tlib::gtest::view_strides({6,3,5,2}, pia), wc = detail::generate_strides(nc,pic);
	auto const plan = [&](unsigned fused){ return detail::plan(fused, detail::kernel::blas, 3u, 4u, na.data(), wa.data(), pia.data(), nb.data(), nc.data(), wc.data(), pic.data()); };
	EXPECT_EQ(plan(0u).rows(), 4u);
	EXPECT_EQ(plan(0u).calls(), 6u);
	EXPECT_THROW(plan(2u), std::runtime_error);
}

TEST(TensorTimesVector, ContiguousAndCutStrides)
{
	namespace d = detail;
	using v = std::vector<std::size_t>;
	auto const check = [](v n, v w, v pi){ return d::is_valid_view_strides(n.data(), w.data(), pi.data(), unsigned(n.size())); };
	EXPECT_TRUE (check({4,3,5}, {1,4,12}, {1,2,3}));    // complete
	EXPECT_TRUE (check({4,3,5}, {1,6,24}, {1,2,3}));    // cut modes
	EXPECT_TRUE (check({4,3,5}, {15,5,1}, {3,2,1}));    // last-order
	EXPECT_TRUE (check({4,1,5}, {1,7,4}, {1,2,3}));     // the stride of an extent 1 is free
	EXPECT_FALSE(check({4,3,5}, {2,8,24}, {1,2,3}));    // step in the innermost mode
	EXPECT_FALSE(check({4,3,5}, {1,3,12}, {1,2,3}));    // overlap
	EXPECT_FALSE(check({4,3,5}, {1,4,8}, {1,2,3}));     // overlap
	EXPECT_FALSE(check({4,3,5}, {1,0,12}, {1,2,3}));    // zero stride
	EXPECT_FALSE(check({4,3,5}, {12,4,1}, {1,2,3}));    // strides that decrease along the layout
}

TEST(TensorTimesVector, UnsupportedStridesAndLayoutsThrow)
{
	auto rng = std::mt19937(3u);
	auto const na = std::vector<std::size_t>{6,5,4}, pia = std::vector<std::size_t>{1,2,3};
	for(auto q = 1ul; q <= 3ul; ++q){
		auto call = [&](tlib::gtest::ttv_problem<double>& pr){
			ttv(execution_policy::seq_blas, slicing_policy::subtensor, fusion_policy::none, pr.q, pr.p, pr.a(), pr.na.data(), pr.wa.data(), pr.pia.data(),
			    pr.b.data(), pr.nb.data(), pr.c(), pr.nc.data(), pr.wc.data(), pr.pic.data());
		};
		auto step = tlib::gtest::make_problem<double>(q, na, pia, false, rng);
		step.wa[0] = 2;                                                 // a step in the innermost mode
		EXPECT_THROW(call(step), std::runtime_error);
		auto overlap = tlib::gtest::make_problem<double>(q, na, pia, false, rng);
		overlap.wa[1] = 3;                                              // rows overlap
		EXPECT_THROW(call(overlap), std::runtime_error);
		auto cstep = tlib::gtest::make_problem<double>(q, na, pia, false, rng);
		cstep.wc[0] = 2;                                                // a step in C
		EXPECT_THROW(call(cstep), std::runtime_error);
		auto layout = tlib::gtest::make_problem<double>(q, na, pia, false, rng);
		std::swap(layout.pic[0], layout.pic[1]);                        // C is not in the layout of A without mode q
		EXPECT_ANY_THROW(call(layout));
	}
	// case 1 to 5 as well: pic is checked against pia for order 2
	auto pr = tlib::gtest::make_problem<double>(1ul, {5,4}, {1,2}, false, rng);
	pr.pic = {2};
	EXPECT_ANY_THROW(ttv(execution_policy::seq, slicing_policy::subtensor, fusion_policy::none, pr.q, pr.p, pr.a(), pr.na.data(), pr.wa.data(), pr.pia.data(),
	                     pr.b.data(), pr.nb.data(), pr.c(), pr.nc.data(), pr.wc.data(), pr.pic.data()));
}

TEST(TensorTimesVector, OrderOne)
{
	check_order_one<double,execution_policy::sequential_t,slicing_policy::subtensor_t,fusion_policy::none_t>();
	check_order_one<float ,execution_policy::sequential_blas_t,slicing_policy::subtensor_t,fusion_policy::none_t>();
	check_order_one<double,execution_policy::parallel_t,slicing_policy::subtensor_t,fusion_policy::none_t>();
	check_order_one<double,execution_policy::parallel_blas_t,slicing_policy::subtensor_t,fusion_policy::all_t>();
	check_order_one<double,execution_policy::parallel_loop_t,slicing_policy::subtensor_t,fusion_policy::all_t>();
	check_order_one<double,execution_policy::combined_t,slicing_policy::combined_t,fusion_policy::all_t>();
}

TEST(TensorTimesVector, LargeExtentsAndFloat)
{
	namespace ep = execution_policy; namespace sp = slicing_policy; namespace fp = fusion_policy;
	check_large<double,ep::sequential_t,sp::subtensor_t,fp::none_t>();
	check_large<double,ep::sequential_blas_t,sp::subtensor_t,fp::none_t>();
	check_large<double,ep::parallel_t,sp::subtensor_t,fp::none_t>();
	check_large<float ,ep::parallel_t,sp::subtensor_t,fp::none_t>();
	check_large<float ,ep::parallel_blas_t,sp::slice_t,fp::all_t>();
	check_large<float ,ep::parallel_loop_t,sp::slice_t,fp::all_t>();
	check_large<double,ep::parallel_loop_t,sp::subtensor_t,fp::all_t>();
	check_large<float ,ep::parallel_taskloop_t,sp::subtensor_t,fp::none_t>();
	check_large<double,ep::combined_t,sp::combined_t,fp::all_t>();
	check_large<float ,ep::parallel_loop_blas_t,sp::subtensor_t,fp::all_t>(0u);
}

TEST(TensorTimesVector, FloatEveryPolicy)
{
	namespace ep = execution_policy; namespace sp = slicing_policy; namespace fp = fusion_policy;
	check_tensor_times_vector<float,std::size_t,ep::sequential_t,sp::subtensor_t,fp::none_t,3u>(2u,3);
	check_tensor_times_vector<float,std::size_t,ep::sequential_blas_t,sp::slice_t,fp::none_t,3u>(2u,3);
	check_tensor_times_vector<float,std::size_t,ep::parallel_t,sp::subtensor_t,fp::none_t,4u>(2u,2);
	check_tensor_times_vector<float,std::size_t,ep::parallel_loop_t,sp::subtensor_t,fp::all_t,4u>(2u,2);
	check_tensor_times_vector<float,std::size_t,ep::combined_t,sp::combined_t,fp::all_t,3u>(2u,3);
}

// ttv leaves the BLAS threads and the OpenMP threads of the caller as it found them
TEST(TensorTimesVector, CallerThreadsAreRestored)
{
	namespace ep = execution_policy; namespace sp = slicing_policy; namespace fp = fusion_policy;
	auto rng = std::mt19937(11u);
	auto const saved = omp_get_max_threads();
	detail::set_blas_threads(2);   // BLIS reports no count before its first set, and the scope restores only a count
	omp_set_num_threads(3);
	auto const blas_before = detail::get_blas_threads();
	for(auto q = 1ul; q <= 3ul; ++q){
		auto pr = tlib::gtest::make_problem<double>(q, {40,40,40}, {1,2,3}, false, rng);
		run_policy(ep::par_blas, sp::subtensor, fp::all, pr);
		EXPECT_EQ(omp_get_max_threads(), 3);
		EXPECT_EQ(detail::get_blas_threads(), blas_before);
		pr = tlib::gtest::make_problem<double>(q, {40,40,40}, {1,2,3}, false, rng);
		run_policy(ep::par_blas_loop, sp::slice, fp::all, pr, 2u);
		EXPECT_EQ(omp_get_max_threads(), 3);
		EXPECT_EQ(detail::get_blas_threads(), blas_before);
		pr = tlib::gtest::make_problem<double>(q, {40,40,40}, {1,2,3}, false, rng);
		run_policy(ep::combined, sp::combined, fp::all, pr);
		EXPECT_EQ(omp_get_max_threads(), 3);
		EXPECT_EQ(detail::get_blas_threads(), blas_before);
	}
	omp_set_num_threads(saved);
}

// the own parallel kernels take the number of threads of the request, here fewer than the cores and more than the cores
TEST(TensorTimesVector, OwnKernelsOnRequestedThreads)
{
	auto rng = std::mt19937(13u);
	auto const cores = detail::get_number_cores();
	for(auto threads : {1u, 2u, 3u, cores, 2u*cores})
		for(auto q = 1ul; q <= 3ul; ++q)
			for(auto const& pia : {std::vector<std::size_t>{1,2,3}, std::vector<std::size_t>{3,2,1}}){
				auto pr = tlib::gtest::make_problem<double>(q, {70,37,5}, pia, false, rng);
				auto const pl = detail::plan(detail::plan::subtensors, detail::kernel::own, unsigned(q), 3u, pr.na.data(), pr.wa.data(), pr.pia.data(), pr.nb.data(), pr.nc.data(), pr.wc.data(), pr.pic.data());
				if(pl.single()){
					pl.run_single(pr.a(), pr.b.data(), pr.c(), threads);
					tlib::gtest::expect_matches_reference(pr);
				}
			}
}


// splits the one gemv of cases 6 and 7 into chunks with both kernels and every configuration and checks C
template<class value_type, unsigned rank>
inline void check_chunks(const std::size_t init, const std::size_t steps)
{
	auto const shapes  = tlib::gtest::generate_shapes<std::size_t,rank> (std::vector<std::size_t>(rank,init),std::vector<std::size_t>(rank,steps));
	auto const layouts = tlib::gtest::generate_permutations<std::size_t,rank> ();
	auto const cores   = detail::get_number_cores();
	auto rng = std::mt19937(17u);

	auto configs = std::vector<detail::config>{
		{1u, 1u, detail::schedule::sequential},
		{cores, 1u, detail::schedule::loop},
		{cores, 1u, detail::schedule::task}};
	if(cores >= 2u){
		configs.push_back({cores/2u, 2u, detail::schedule::loop});
		// fewer threads than cores on the first cores
		configs.push_back({1u, cores/2u, detail::schedule::sequential, true, detail::placement::compact});
		configs.push_back({cores/2u, 1u, detail::schedule::loop, true, detail::placement::compact});
		configs.push_back({1u, 1u, detail::schedule::sequential, true, detail::placement::compact});
	}
	if(cores >= 4u)
		configs.push_back({cores/4u, 2u, detail::schedule::loop, true, detail::placement::compact});

	for(auto const& na : shapes)
		for(auto const& pia : layouts)
			for(auto q = 1ul; q <= rank; ++q){
				if(!detail::is_case<6>(rank,q,pia.data()) && !detail::is_case<7>(rank,q,pia.data()))
					continue;
				auto const nn = unsigned(std::accumulate(na.begin(),na.end(), std::size_t{1}, std::multiplies<>()) / na[q-1]);
				for(auto k : {detail::kernel::blas, detail::kernel::own})
				for(auto chunks : {1u, 2u, 3u, nn})
				for(auto const& cf : configs){
					if(chunks > nn) continue;
					auto pr = tlib::gtest::make_problem<value_type>(q, na, pia, false, rng);
					auto const pl = detail::plan(detail::plan::slices, k, unsigned(q), rank, pr.na.data(), pr.wa.data(), pr.pia.data(), pr.nb.data(), pr.nc.data(), pr.wc.data(), pr.pic.data(), chunks);
					EXPECT_EQ(pl.calls(), chunks);
					detail::execute(pl, cf, pr.a(), pr.b.data(), pr.c());
					SCOPED_TRACE("q=" + std::to_string(q) + " chunks=" + std::to_string(chunks) + " loop=" + std::to_string(cf.loop_threads) + " blas=" + std::to_string(cf.blas_threads));
					tlib::gtest::expect_matches_reference(pr);
				}
			}
}

TEST(TensorTimesVector, ChunksOfCases6And7)
{
	check_chunks<double,3u>(2u,3);
	check_chunks<float ,3u>(2u,2);
	check_chunks<double,4u>(2u,2);
}

TEST(TensorTimesVector, InvalidChunksThrow)
{
	auto const na  = std::vector<std::size_t>{4,3,5,2}, pia = std::vector<std::size_t>{1,2,3,4};
	auto const wa  = detail::generate_strides(na,pia);
	auto const plan = [&](std::size_t m, unsigned chunks){
		auto const nb  = std::vector<std::size_t>{na[m-1]};
		auto const pic = detail::generate_output_layout(pia,m), nc = detail::generate_output_shape(na,m);
		auto const wc  = detail::generate_strides(nc,pic);
		return detail::plan(1u, detail::kernel::blas, unsigned(m), 4u, na.data(), wa.data(), pia.data(), nb.data(), nc.data(), wc.data(), pic.data(), chunks);
	};
	EXPECT_NO_THROW(plan(1ul, 30u));               // m = 1 = pi_1, case 6 with nn = 30
	EXPECT_THROW(plan(1ul, 31u), std::runtime_error);
	EXPECT_THROW(plan(1ul, 0u), std::runtime_error);
	EXPECT_THROW(plan(3ul, 2u), std::runtime_error); // case 8
}


TEST(TensorTimesVector, SequentialSubtensorNone)
{
	using value_type       = double;
	using size_type        = std::size_t;
	using execution_policy = execution_policy::sequential_t;
	using slicing_policy   = slicing_policy::subtensor_t;
	using fusion_policy    = fusion_policy::none_t;

	check_tensor_times_vector<value_type,size_type,execution_policy,slicing_policy,fusion_policy,2u>(2u,3);
	check_tensor_times_vector<value_type,size_type,execution_policy,slicing_policy,fusion_policy,3u>(2u,3);
	check_tensor_times_vector<value_type,size_type,execution_policy,slicing_policy,fusion_policy,4u>(2u,3);
}


TEST(TensorTimesVector, SequentialBlasSubtensorNone)
{
	using value_type       = double;
	using size_type        = std::size_t;
	using execution_policy = execution_policy::sequential_blas_t;
	using slicing_policy   = slicing_policy::subtensor_t;
	using fusion_policy    = fusion_policy::none_t;

	check_tensor_times_vector<value_type,size_type,execution_policy,slicing_policy,fusion_policy,2u>(2u,3);
	check_tensor_times_vector<value_type,size_type,execution_policy,slicing_policy,fusion_policy,3u>(2u,3);
	check_tensor_times_vector<value_type,size_type,execution_policy,slicing_policy,fusion_policy,4u>(2u,3);
}


TEST(TensorTimesVector, ParallelSubtensorNone)
{
	using value_type       = double;
	using size_type        = std::size_t;
	using execution_policy = execution_policy::parallel_t;
	using slicing_policy   = slicing_policy::subtensor_t;
	using fusion_policy    = fusion_policy::none_t;

	check_tensor_times_vector<value_type,size_type,execution_policy,slicing_policy,fusion_policy,2u>(2,3);
	check_tensor_times_vector<value_type,size_type,execution_policy,slicing_policy,fusion_policy,3u>(2,3);
	check_tensor_times_vector<value_type,size_type,execution_policy,slicing_policy,fusion_policy,4u>(2,3);
}


TEST(TensorTimesVector, ParallelLoopSubtensorNone)
{
	using value_type       = double;
	using size_type        = std::size_t;
	using execution_policy = execution_policy::parallel_loop_t;
	using slicing_policy   = slicing_policy::subtensor_t;
	using fusion_policy    = fusion_policy::none_t;

	check_tensor_times_vector<value_type,size_type,execution_policy,slicing_policy,fusion_policy,2u>(2,3);
	check_tensor_times_vector<value_type,size_type,execution_policy,slicing_policy,fusion_policy,3u>(2,3);
	check_tensor_times_vector<value_type,size_type,execution_policy,slicing_policy,fusion_policy,4u>(2,3);
}


TEST(TensorTimesVector, ParallelLoopSubtensorAll)
{
	using value_type       = double;
	using size_type        = std::size_t;
	using execution_policy = execution_policy::parallel_loop_t;
	using slicing_policy   = slicing_policy::subtensor_t;
	using fusion_policy    = fusion_policy::all_t;

	check_tensor_times_vector<value_type,size_type,execution_policy,slicing_policy,fusion_policy,2u>(2,3);
	check_tensor_times_vector<value_type,size_type,execution_policy,slicing_policy,fusion_policy,3u>(2,3);
	check_tensor_times_vector<value_type,size_type,execution_policy,slicing_policy,fusion_policy,4u>(2,3);
}

TEST(TensorTimesVector, ParallelTaskSubtensor)
{
	using value_type       = double;
	using size_type        = std::size_t;
	using execution_policy = execution_policy::parallel_task_t;
	using slicing_policy   = slicing_policy::subtensor_t;
	using fusion_policy    = fusion_policy::none_t;

	check_tensor_times_vector<value_type,size_type,execution_policy,slicing_policy,fusion_policy,2u>(2,3);
	check_tensor_times_vector<value_type,size_type,execution_policy,slicing_policy,fusion_policy,3u>(2,3);
	check_tensor_times_vector<value_type,size_type,execution_policy,slicing_policy,fusion_policy,4u>(2,3);
}

TEST(TensorTimesVector, ParallelTaskLoopSubtensor)
{
	using value_type       = double;
	using size_type        = std::size_t;
	using execution_policy = execution_policy::parallel_taskloop_t;
	using slicing_policy   = slicing_policy::subtensor_t;
	using fusion_policy    = fusion_policy::none_t;

	check_tensor_times_vector<value_type,size_type,execution_policy,slicing_policy,fusion_policy,2u>(2,3);
	check_tensor_times_vector<value_type,size_type,execution_policy,slicing_policy,fusion_policy,3u>(2,3);
	check_tensor_times_vector<value_type,size_type,execution_policy,slicing_policy,fusion_policy,4u>(2,3);
}

TEST(TensorTimesVector, ParallelBlasSubtensorAll)
{
	using value_type       = double;
	using size_type        = std::size_t;
	using execution_policy = execution_policy::parallel_blas_t;
	using slicing_policy   = slicing_policy::subtensor_t;
	using fusion_policy    = fusion_policy::all_t;

	check_tensor_times_vector<value_type,size_type,execution_policy,slicing_policy,fusion_policy,2u>(2,3);
	check_tensor_times_vector<value_type,size_type,execution_policy,slicing_policy,fusion_policy,3u>(2,3);
	check_tensor_times_vector<value_type,size_type,execution_policy,slicing_policy,fusion_policy,4u>(2,3);
}






TEST(TensorTimesVector, SequentialSlicesNone)
{
	using value_type       = double;
	using size_type        = std::size_t;
	using execution_policy = execution_policy::sequential_t;
	using slicing_policy   = slicing_policy::slice_t;
	using fusion_policy    = fusion_policy::none_t;

	check_tensor_times_vector<value_type,size_type,execution_policy,slicing_policy,fusion_policy,2u>(2u,3u);
	check_tensor_times_vector<value_type,size_type,execution_policy,slicing_policy,fusion_policy,3u>(2u,3u);
	check_tensor_times_vector<value_type,size_type,execution_policy,slicing_policy,fusion_policy,4u>(2u,3u);
}

TEST(TensorTimesVector, SequentialBlasSlicesNone)
{
	using value_type       = double;
	using size_type        = std::size_t;
	using execution_policy = execution_policy::sequential_blas_t;
	using slicing_policy   = slicing_policy::slice_t;
	using fusion_policy    = fusion_policy::none_t;

	check_tensor_times_vector<value_type,size_type,execution_policy,slicing_policy,fusion_policy,2u>(2u,3u);
	check_tensor_times_vector<value_type,size_type,execution_policy,slicing_policy,fusion_policy,3u>(2u,3u);
	check_tensor_times_vector<value_type,size_type,execution_policy,slicing_policy,fusion_policy,4u>(2u,3u);
}


TEST(TensorTimesVector, ParallelSlicesNone)
{
	using value_type       = double;
	using size_type        = std::size_t;
	using execution_policy = execution_policy::parallel_t;
	using slicing_policy   = slicing_policy::slice_t;
	using fusion_policy    = fusion_policy::none_t;

	check_tensor_times_vector<value_type,size_type,execution_policy,slicing_policy,fusion_policy,2u>(2,3);
	check_tensor_times_vector<value_type,size_type,execution_policy,slicing_policy,fusion_policy,3u>(2,3);
	check_tensor_times_vector<value_type,size_type,execution_policy,slicing_policy,fusion_policy,4u>(2,3);
}


TEST(TensorTimesVector, ParallelLoopSlicesNone)
{
	using value_type       = double;
	using size_type        = std::size_t;
	using execution_policy = execution_policy::parallel_loop_t;
	using slicing_policy   = slicing_policy::slice_t;
	using fusion_policy    = fusion_policy::none_t;

	check_tensor_times_vector<value_type,size_type,execution_policy,slicing_policy,fusion_policy,2u>(2,3);
	check_tensor_times_vector<value_type,size_type,execution_policy,slicing_policy,fusion_policy,3u>(2,3);
	check_tensor_times_vector<value_type,size_type,execution_policy,slicing_policy,fusion_policy,4u>(2,3);
}


TEST(TensorTimesVector, ParallelTaskSlicesNone)
{
	using value_type       = double;
	using size_type        = std::size_t;
	using execution_policy = execution_policy::parallel_task_t;
	using slicing_policy   = slicing_policy::slice_t;
	using fusion_policy    = fusion_policy::none_t;

	check_tensor_times_vector<value_type,size_type,execution_policy,slicing_policy,fusion_policy,2u>(2,3);
	check_tensor_times_vector<value_type,size_type,execution_policy,slicing_policy,fusion_policy,3u>(2,3);
	check_tensor_times_vector<value_type,size_type,execution_policy,slicing_policy,fusion_policy,4u>(2,3);
}

TEST(TensorTimesVector, ParallelTaskLoopSlicesNone)
{
	using value_type       = double;
	using size_type        = std::size_t;
	using execution_policy = execution_policy::parallel_taskloop_t;
	using slicing_policy   = slicing_policy::slice_t;
	using fusion_policy    = fusion_policy::none_t;

	check_tensor_times_vector<value_type,size_type,execution_policy,slicing_policy,fusion_policy,2u>(2,3);
	check_tensor_times_vector<value_type,size_type,execution_policy,slicing_policy,fusion_policy,3u>(2,3);
	check_tensor_times_vector<value_type,size_type,execution_policy,slicing_policy,fusion_policy,4u>(2,3);
}


TEST(TensorTimesVector, ParallelLoopSlicesOuter)
{
	using value_type       = double;
	using size_type        = std::size_t;
	using execution_policy = execution_policy::parallel_loop_t;
	using slicing_policy   = slicing_policy::slice_t;
	using fusion_policy    = fusion_policy::outer_t;

	check_tensor_times_vector<value_type,size_type,execution_policy,slicing_policy,fusion_policy,2u>(2,3);
	check_tensor_times_vector<value_type,size_type,execution_policy,slicing_policy,fusion_policy,3u>(2,3);
	check_tensor_times_vector<value_type,size_type,execution_policy,slicing_policy,fusion_policy,4u>(2,3);
}


TEST(TensorTimesVector, ParallelLoopSlicesAll)
{
	using value_type       = double;
	using size_type        = std::size_t;
	using execution_policy = execution_policy::parallel_loop_t;
	using slicing_policy   = slicing_policy::slice_t;
	using fusion_policy    = fusion_policy::all_t;

	check_tensor_times_vector<value_type,size_type,execution_policy,slicing_policy,fusion_policy,2u>(2,3);
	check_tensor_times_vector<value_type,size_type,execution_policy,slicing_policy,fusion_policy,3u>(2,3);
	check_tensor_times_vector<value_type,size_type,execution_policy,slicing_policy,fusion_policy,4u>(2,3);
}

TEST(TensorTimesVector, ThreadedBlasSlicesAll)
{
	using value_type       = double;
	using size_type        = std::size_t;
	using execution_policy = execution_policy::parallel_blas_t;
	using slicing_policy   = slicing_policy::slice_t;
	using fusion_policy    = fusion_policy::all_t;

	check_tensor_times_vector<value_type,size_type,execution_policy,slicing_policy,fusion_policy,2u>(2,3);
	check_tensor_times_vector<value_type,size_type,execution_policy,slicing_policy,fusion_policy,3u>(2,3);
	check_tensor_times_vector<value_type,size_type,execution_policy,slicing_policy,fusion_policy,4u>(2,3);
}


TEST(TensorTimesVector, Combined)
{
	using value_type       = double;
	using size_type        = std::size_t;
	using execution_policy = execution_policy::combined_t;
	using slicing_policy   = slicing_policy::combined_t;
	using fusion_policy    = fusion_policy::all_t;

	check_tensor_times_vector<value_type,size_type,execution_policy,slicing_policy,fusion_policy,2u>(2,3);
	check_tensor_times_vector<value_type,size_type,execution_policy,slicing_policy,fusion_policy,3u>(2,3);
	check_tensor_times_vector<value_type,size_type,execution_policy,slicing_policy,fusion_policy,4u>(2,3);
}


TEST(TensorTimesVector, ParallelLoopBlasSlicesAll)
{
	using value_type       = double;
	using size_type        = std::size_t;
	using execution_policy = execution_policy::parallel_loop_blas_t;
	using slicing_policy   = slicing_policy::slice_t;
	using fusion_policy    = fusion_policy::all_t;

	check_tensor_times_vector<value_type,size_type,execution_policy,slicing_policy,fusion_policy,2u>(2,2);
	check_tensor_times_vector<value_type,size_type,execution_policy,slicing_policy,fusion_policy,3u>(2,2);
	check_tensor_times_vector<value_type,size_type,execution_policy,slicing_policy,fusion_policy,4u>(2,2);
}


TEST(TensorTimesVector, ParallelLoopBlasSubtensorAll)
{
	using value_type       = double;
	using size_type        = std::size_t;
	using execution_policy = execution_policy::parallel_loop_blas_t;
	using slicing_policy   = slicing_policy::subtensor_t;
	using fusion_policy    = fusion_policy::all_t;

	check_tensor_times_vector<value_type,size_type,execution_policy,slicing_policy,fusion_policy,2u>(2,2);
	check_tensor_times_vector<value_type,size_type,execution_policy,slicing_policy,fusion_policy,3u>(2,2);
	check_tensor_times_vector<value_type,size_type,execution_policy,slicing_policy,fusion_policy,4u>(2,2);
}


TEST(TensorTimesVector, ParallelLoopBlasSlicesAllThreadSplits)
{
	using value_type       = double;
	using size_type        = std::size_t;
	using execution_policy = execution_policy::parallel_loop_blas_t;
	using slicing_policy   = slicing_policy::slice_t;
	using fusion_policy    = fusion_policy::all_t;

	auto const cores = detail::get_number_cores();

	// small shapes keep the test cheap; 0 picks the split automatically, 2*cores is clamped
	for(auto loop_threads : {0u, 1u, 2u, 2u*cores}){
		check_tensor_times_vector<value_type,size_type,execution_policy,slicing_policy,fusion_policy,3u>(2,2, loop_threads);
		check_tensor_times_vector<value_type,size_type,execution_policy,slicing_policy,fusion_policy,4u>(2,2, loop_threads);
	}
}


TEST(TensorTimesVector, ParallelLoopBlasSubtensorAllThreadSplits)
{
	using value_type       = double;
	using size_type        = std::size_t;
	using execution_policy = execution_policy::parallel_loop_blas_t;
	using slicing_policy   = slicing_policy::subtensor_t;
	using fusion_policy    = fusion_policy::all_t;

	auto const cores = detail::get_number_cores();

	for(auto loop_threads : {0u, 1u, 2u, 2u*cores}){
		check_tensor_times_vector<value_type,size_type,execution_policy,slicing_policy,fusion_policy,3u>(2,2, loop_threads);
		check_tensor_times_vector<value_type,size_type,execution_policy,slicing_policy,fusion_policy,4u>(2,2, loop_threads);
	}
}


TEST(SplitThreads, ProductNeverExceedsCores)
{
	auto const cores = detail::get_number_cores();
	for(auto loop_threads : {0u, 1u, 2u, 3u, cores/2u, cores, 2u*cores})
		for(auto iterations : {std::size_t{1}, std::size_t{2}, std::size_t{cores}, std::size_t{1000}}){
			auto const split = detail::split_threads(loop_threads, iterations);
			EXPECT_GE(split.loop_threads, 1u);
			EXPECT_GE(split.blas_threads, 1u);
			EXPECT_LE(split.loop_threads*split.blas_threads, cores);
			if(loop_threads == 0u){
				EXPECT_EQ(split.loop_threads, std::min<std::size_t>(iterations, cores));
			}
		}
}


#ifdef USE_MKL
TEST(SplitThreads, InnerBlasThreadsRestoreMklValue)
{
	mkl_set_num_threads_local(3);
	{
		auto const inner = detail::inner_blas_threads{1u};
		EXPECT_EQ(mkl_get_max_threads(), 1);
	}
	EXPECT_EQ(mkl_get_max_threads(), 3);
	mkl_set_num_threads_local(0);
}
#endif


#if defined USE_MKL || defined USE_BLIS
// MKL and BLIS keep the BLAS threads per thread, the OpenMP pool threads must get their previous value back
TEST(SplitThreads, InnerBlasThreadsDoNotLeakIntoLoopThreads)
{
	auto const nested = detail::nested_parallelism{};
	int before[2] = {}, after[2] = {};
	#pragma omp parallel num_threads(2)
	before[omp_get_thread_num()] = detail::get_blas_threads();
	#pragma omp parallel num_threads(2)
	{
		auto const inner = detail::inner_blas_threads{unsigned(before[omp_get_thread_num()]) + 1u};
	}
	#pragma omp parallel num_threads(2)
	after[omp_get_thread_num()] = detail::get_blas_threads();
	EXPECT_EQ(after[0], before[0]);
	EXPECT_EQ(after[1], before[1]);
}
#endif

#ifdef __linux__
// With OMP_PROC_BIND the mask of the main thread shows one place only, the cores must still cover all places
TEST(SplitThreads, CoresWithinProcessCpus)
{
	auto cpus = std::set<int>{};
	for(int p = 0; p < omp_get_num_places(); ++p){
		auto ids = std::vector<int>(std::size_t(omp_get_place_num_procs(p)));
		omp_get_place_proc_ids(p, ids.data());
		cpus.insert(ids.begin(), ids.end());
	}
	auto mask = cpu_set_t{};
	CPU_ZERO(&mask);
	ASSERT_EQ(sched_getaffinity(0, sizeof(mask), &mask), 0);
	auto const limit = cpus.empty() ? unsigned(CPU_COUNT(&mask)) : unsigned(cpus.size());
	auto const cores = detail::get_number_cores();
	EXPECT_GE(cores, 1u);
	EXPECT_LE(cores, limit);
	if(auto const places = std::getenv("OMP_PLACES"); places && std::string(places) == "cores"){
		EXPECT_EQ(cores, unsigned(omp_get_num_places()));
	}
}
#endif
