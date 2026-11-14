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

#include <set>
#include <string>
#include <vector>
#include <numeric>

using namespace tlib::ttv;


template<class value_type, class size_type>
inline void 
ttv_init_recursive(
	const size_type r,
	const size_type q1,
	size_type j,
	size_type& k,
	std::vector<value_type> & a, 
	std::vector<size_type> const& na, 
	std::vector<size_type> const& wa, 
	std::vector<size_type> const& pia)
{
	if(r==q1)
		ttv_init_recursive(r-1,q1,j,k, a, na, wa, pia);
	else if(r>0 && r!=q1)
		for(auto i = 0ul; i < na[pia[r-1]-1]; ++i, j+=wa[pia[r-1]-1])
			ttv_init_recursive(r-1,q1,j,k, a, na, wa, pia);
	else
		for(auto i = 0ul; i < na[pia[q1-1]-1]; ++i, j+=wa[pia[q1-1]-1])
			a[j] = ++k;
}

template<class value_type, class size_type>
inline void ttv_init(
	size_type const q,
	std::vector<value_type> & a, 
	std::vector<size_type> const& na, 
	std::vector<size_type> const& wa, 
	std::vector<size_type> const& pia)
{
	assert(na.size() == wa .size());
	assert(wa.size() == pia.size());
	
	const size_type p  = na.size();	
	assert(p>=2);
	assert(1<=q && q <= p);
	
	const size_type q1 = detail::inverse_mode(pia.begin(), pia.end(), q );
	assert(1<=q1 && q1 <= p);
		
	size_type k = 0ul;
	
	ttv_init_recursive(p,q1,0ul,k,a,na,wa,pia);
}



template<class value_type, class size_type, class function_type>
inline void 
ttv_check_recursive(
	const size_type r,
	const size_type q1,
	size_type j,	
	std::vector<value_type> const& a, 
	std::vector<size_type> const& na, 
	std::vector<size_type> const& wa, 
	std::vector<size_type> const& pia,
	function_type compute_element)
{
	if(r>0)
		for(auto i = 0ul; i < na[pia[r-1]-1]; ++i, j+=wa[pia[r-1]-1])
			ttv_check_recursive(r-1,q1,j, a, na, wa, pia, compute_element);	
	else	
		EXPECT_FLOAT_EQ(a[j],compute_element(j+1));
}



template<class value_type, class size_type, class execution_policy, class slicing_policy, class fusion_policy, class ... extra_t>
inline void 
ttv_check(
	execution_policy ep, slicing_policy sp, fusion_policy fp,
	size_type const q, // mode   
	std::vector<value_type> const& a,
	std::vector<value_type> const& b,
	std::vector<size_type> const& na, // shape tuple for a
	std::vector<size_type> const& wa, // stride tuple for a
	std::vector<size_type> const& pia, // layout tuple for a
	extra_t ... extra)
{
	assert(na.size() == wa .size());
	assert(wa.size() == pia.size());
	
	const size_type p  = na.size();	
	
	assert(1u < p);
	assert(1u <= q && q <= p);
	
	auto const nq = na.at(q-1);

	auto pic = detail::generate_output_layout(pia,q);
	auto nc  = detail::generate_output_shape (na ,q);	
	auto wc  = detail::generate_strides      (nc ,pic );
	
	auto nb  = std::vector<size_type>{b.size()};
	
	auto nnc = std::accumulate(nc.begin(),nc.end(), 1ul, std::multiplies<size_type>());
	
	auto c = std::vector(nnc,value_type{});
	
	if constexpr (sizeof...(extra) == 0)
		ttv(ep,sp,fp,  q,p,  a.data(), na.data(), wa.data(), pia.data(), b.data(), nb.data(), c.data(), nc.data(), wc.data(), pic.data());
	else
		detail::ttv(ep,sp,fp,  unsigned(q),unsigned(p), extra...,  a.data(), na.data(), wa.data(), pia.data(), b.data(), nb.data(), c.data(), nc.data(), wc.data(), pic.data());
	
	
//	std::cout <<"c = [ "; std::copy(c.begin(), c.end(), std::ostream_iterator<value_type>(std::cout, " ")); std::cout <<"];" << std::endl;
	
	auto compute_element = [nq](size_type i){return (nq*nq*(2ul*i-1ul)+nq)/2ul;};
	
	auto q1 = detail::inverse_mode(pia.begin(),pia.end(),q);	
	assert(2u <= p);
	assert(1u <= q1 && q1 <= p);
	
//	std::cout << "q=" << q << ", q1=" << q1 << std::endl;
	
	ttv_check_recursive(p-1, q1, 0ul, c, nc, wc, pic, compute_element) ;
	
}



// extra arguments are passed to detail::ttv after the order p, e.g. the number of loop threads
template<class value_type, class size_type, class execution_policy, class slicing_policy, class fusion_policy, unsigned rank, class ... extra_t>
inline void check_tensor_times_vector(const size_type init, const size_type steps, extra_t ... extra)
{

	auto init_v  = std::vector<size_type>(rank,init );
	auto steps_v = std::vector<size_type>(rank,steps);

	auto shapes  = tlib::gtest::generate_shapes      <size_type,rank> (init_v,steps_v);
	auto layouts = tlib::gtest::generate_permutations<size_type,rank> (); 
	
	auto ep = execution_policy();
	auto sp = slicing_policy();
	auto fp = fusion_policy();

	for(auto const& na : shapes)
	{

		assert(detail::is_valid_shape(na.begin(), na.end()));

		auto nna = std::accumulate(na.begin(),na.end(), 1ul, std::multiplies<size_type>());		
		auto a   = std::vector<value_type>(nna,value_type{});		

		for(auto const& pia : layouts)
		{
			assert(detail::is_valid_layout(pia.begin(), pia.end()));

			auto wa = detail::generate_strides (na ,pia );
			
			assert(detail::is_valid_strides(pia.begin(), pia.end(),wa.begin()));

			for(auto q = 1ul; q <= rank; ++q)
			{
				ttv_init(q,a,na,wa,pia);
				
				auto b = std::vector(na[q-1],value_type{1});
				
//				std::cout <<"a = [ "; std::copy(a.begin(), a.end(), std::ostream_iterator<value_type>(std::cout, " ")); std::cout <<"];" << std::endl;

				ttv_check(ep,sp,fp,  q,a,b,na,wa,pia, extra...);
			}
//			std::cout << std::endl;
		}
	}
}


// runs every valid number of fused modes with both kernels and every configuration through plan and execute and checks C
template<class value_type, class size_type, unsigned rank>
inline void check_fused_modes(const size_type init, const size_type steps)
{
	auto const shapes  = tlib::gtest::generate_shapes      <size_type,rank> (std::vector<size_type>(rank,init),std::vector<size_type>(rank,steps));
	auto const layouts = tlib::gtest::generate_permutations<size_type,rank> ();
	auto const cores   = detail::get_number_cores();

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

	for(auto const& na : shapes){
		auto a = std::vector<value_type>(std::accumulate(na.begin(),na.end(), 1ul, std::multiplies<size_type>()));
		for(auto const& pia : layouts){
			auto const wa = detail::generate_strides(na,pia);
			for(auto q = 1ul; q <= rank; ++q){
				ttv_init(q,a,na,wa,pia);
				auto const b   = std::vector(na[q-1],value_type{1});
				auto const nb  = std::vector<size_type>{b.size()};
				auto const pic = detail::generate_output_layout(pia,q);
				auto const nc  = detail::generate_output_shape (na ,q);
				auto const wc  = detail::generate_strides      (nc ,pic);
				auto const nq  = na[q-1];
				auto const qh  = detail::inverse_mode(pia.begin(),pia.end(),q);
				auto const max_fused = detail::is_case<8>(rank,q,pia.data()) ? qh-1 : 1u;
				auto const compute_element = [nq](size_type i){return (nq*nq*(2ul*i-1ul)+nq)/2ul;};

				for(auto k : {detail::kernel::blas, detail::kernel::own})
				for(auto fused = 1u; fused <= max_fused; ++fused)
				for(auto const& cf : configs){
					auto c = std::vector<value_type>(std::accumulate(nc.begin(),nc.end(), 1ul, std::multiplies<size_type>()));
					auto const pl = detail::plan(fused, k, unsigned(q), rank, na.data(), wa.data(), pia.data(), nb.data(), nc.data(), wc.data(), pic.data());
					detail::execute(pl, cf, a.data(), b.data(), c.data());
					SCOPED_TRACE("q=" + std::to_string(q) + " fused=" + std::to_string(fused) + " loop=" + std::to_string(cf.loop_threads) + " blas=" + std::to_string(cf.blas_threads));
					ttv_check_recursive(size_type(rank-1), size_type(qh), size_type(0), c, nc, wc, pic, compute_element);
				}
			}
		}
	}
}

TEST(TensorTimesVector, EveryNumberOfFusedModes)
{
	check_fused_modes<double,std::size_t,3u>(2u,3);
	check_fused_modes<double,std::size_t,4u>(2u,2);
	check_fused_modes<double,std::size_t,5u>(2u,1);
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


// splits the one gemv of cases 6 and 7 into chunks with both kernels and every configuration and checks C
template<class value_type, class size_type, unsigned rank>
inline void check_chunks(const size_type init, const size_type steps)
{
	auto const shapes  = tlib::gtest::generate_shapes      <size_type,rank> (std::vector<size_type>(rank,init),std::vector<size_type>(rank,steps));
	auto const layouts = tlib::gtest::generate_permutations<size_type,rank> ();
	auto const cores   = detail::get_number_cores();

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

	for(auto const& na : shapes){
		auto a = std::vector<value_type>(std::accumulate(na.begin(),na.end(), 1ul, std::multiplies<size_type>()));
		for(auto const& pia : layouts){
			auto const wa = detail::generate_strides(na,pia);
			for(auto q = 1ul; q <= rank; ++q){
				if(!detail::is_case<6>(rank,q,pia.data()) && !detail::is_case<7>(rank,q,pia.data()))
					continue;
				ttv_init(q,a,na,wa,pia);
				auto const b   = std::vector(na[q-1],value_type{1});
				auto const nb  = std::vector<size_type>{b.size()};
				auto const pic = detail::generate_output_layout(pia,q);
				auto const nc  = detail::generate_output_shape (na ,q);
				auto const wc  = detail::generate_strides      (nc ,pic);
				auto const nq  = na[q-1];
				auto const qh  = detail::inverse_mode(pia.begin(),pia.end(),q);
				auto const nn  = unsigned(a.size() / nq);
				auto const compute_element = [nq](size_type i){return (nq*nq*(2ul*i-1ul)+nq)/2ul;};

				for(auto k : {detail::kernel::blas, detail::kernel::own})
				for(auto chunks : {1u, 2u, 3u, nn})
				for(auto const& cf : configs){
					if(chunks > nn) continue;
					auto c = std::vector<value_type>(std::accumulate(nc.begin(),nc.end(), 1ul, std::multiplies<size_type>()));
					auto const pl = detail::plan(detail::plan::slices, k, unsigned(q), rank, na.data(), wa.data(), pia.data(), nb.data(), nc.data(), wc.data(), pic.data(), chunks);
					EXPECT_EQ(pl.calls(), chunks);
					detail::execute(pl, cf, a.data(), b.data(), c.data());
					SCOPED_TRACE("q=" + std::to_string(q) + " chunks=" + std::to_string(chunks) + " loop=" + std::to_string(cf.loop_threads) + " blas=" + std::to_string(cf.blas_threads));
					ttv_check_recursive(size_type(rank-1), size_type(qh), size_type(0), c, nc, wc, pic, compute_element);
				}
			}
		}
	}
}

TEST(TensorTimesVector, ChunksOfCases6And7)
{
	check_chunks<double,std::size_t,3u>(2u,3);
	check_chunks<double,std::size_t,4u>(2u,2);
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
