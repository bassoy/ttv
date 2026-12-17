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

#include <gtest/gtest.h>
#include <cmath>
#include <limits>
#include <vector>
#include <algorithm>
#include <functional>

#include <tlib/ttv.h>
#include "gtest_aux.h"




template<class value_type, class size_type, class blas_functor_type>
inline void check_mtv_help(
		blas_functor_type&& blas_function,
		std::vector<value_type> const& a,
		std::vector<value_type> const& b,
		std::vector<size_type> pia,
		std::vector<size_type> na)
{
	assert(pia.size() == 2u);
	assert(na .size() == 2u);
	
	auto const pic = tlib::ttv::detail::generate_output_layout(pia,2u);
	auto const nc  = tlib::ttv::detail::generate_output_shape (na, 2u);	
	
	auto const m = na[0];
	auto const n = na[1];
	
	assert(m > 0);
	assert(n > 0);	
	assert(n == b.size());
	
	auto c = std::vector<value_type>(m,0);
	
	auto const lda = pia[0]==1?m:n;
	
	blas_function(a.data(),b.data(),c.data(),m,n,lda);
	
/*	
	std::cout << "a = ";
	std::copy(a.begin(),a.end(),std::ostream_iterator<value_type>(std::cout," "));
	std::cout << std::endl;
	
	std::cout << "b = ";
	std::copy(b.begin(),b.end(),std::ostream_iterator<value_type>(std::cout," "));
	std::cout << std::endl;

	std::cout << "c = ";
	std::copy(c.begin(),c.end(),std::ostream_iterator<value_type>(std::cout," "));
	std::cout << std::endl;
*/	

	auto fn = [n](auto i){ return (i*n*(i*n+1))/2; };
	
	for(auto i = 1ul; i <= m; ++i){		
		const auto j = fn(i);				
		const auto k =  i>0ul ? fn(i-1) : 0ul;		
		const auto sum = j-k;
		EXPECT_EQ( c[i-1], sum );
	}


}


template<class value_type, class size_type>
inline void check_mtv_init( std::vector<value_type> & a, std::vector<size_type> const& na, std::vector<size_type> const& pia)
{
	//row-major
	if(pia[1] == 1)
		for(auto i = 0ul; i < na[0]; ++i)
			for(auto j = 0ul; j < na[1]; ++j)
				a[j+i*na[1]] = j+1 + i*na[1];
	//col-major
	else
		for(auto j = 0ul; j < na[1]; ++j)
			for(auto i = 0ul; i < na[0]; ++i)
				a[i+j*na[0]] = i*na[1] + j+1;
	
}


TEST(MatrixTimesVector, Gemv)
{
	using value_type = double;
	using size_type = std::size_t;
	
	auto start = std::vector<size_type>(2u,2u);
	/* auto steps =std::vector<size_type>(2u,8u); */
	auto steps =std::vector<size_type>(2u,10u);
	
	auto shapes   = tlib::gtest::generate_shapes<size_type,2u>(start,steps);
	
	for(auto const& na : shapes) 
	{
		auto const nn = std::accumulate(na.begin(), na.end(), size_type{1} , std::multiplies<size_type>());
		auto a = std::vector<value_type>(nn);
		auto b = std::vector<value_type>(na.at(1),value_type{1});
		
		auto cm = std::vector<size_type>{1,2}; // column-major
		check_mtv_init(a,na,cm);		
		check_mtv_help(tlib::ttv::detail::gemv_col<value_type,size_type>,a,b,cm,na);		
		
		auto rm = std::vector<size_type>{2,1}; // row-major		
		check_mtv_init(a,na,rm);
		check_mtv_help(tlib::ttv::detail::gemv_row<value_type,size_type>,a,b,rm,na);
	}
}


TEST(MatrixTimesVector, GemvParallel)
{
	using value_type = double;
	using size_type = std::size_t;

	// the parallel kernels run on the requested number of threads
	auto const threads = 3u;
	auto const par_col = [threads](auto a, auto b, auto c, auto M, auto N, auto lda){ tlib::ttv::detail::gemv_col_parallel(a,b,c,M,N,lda,threads); };
	auto const par_row = [threads](auto a, auto b, auto c, auto M, auto N, auto lda){ tlib::ttv::detail::gemv_row_parallel(a,b,c,M,N,lda,threads); };
	
	const auto start = std::vector<size_type>(2u,2u);
	/* const auto steps =std::vector<size_type>(2u,8u); */
	const auto steps =std::vector<size_type>(2u,10u);
	
	const auto shapes   = tlib::gtest::generate_shapes<size_type,2u>(start,steps);
	
	for(auto const& na : shapes) 
	{
		auto const nn = std::accumulate(na.begin(), na.end(), size_type{1} , std::multiplies<size_type>());
		auto a = std::vector<value_type>(nn);
		auto b = std::vector<value_type>(na.at(1),value_type{1});
		
		auto cm = std::vector<size_type>{1,2}; // column-major
		check_mtv_init(a,na,cm);		
		check_mtv_help(par_col,a,b,cm,na);		
		
		auto rm = std::vector<size_type>{2,1}; // row-major		
		check_mtv_init(a,na,rm);
		check_mtv_help(par_row,a,b,rm,na);
	}
}


TEST(MatrixTimesVector, GemvBLAS)
{
	using value_type = float;
	using size_type = std::size_t;
	
	const auto start = std::vector<size_type>(2u,2u);
	const auto steps =std::vector<size_type>(2u,8u);
	
	const auto shapes   = tlib::gtest::generate_shapes<size_type,2u>(start,steps);
	
	for(auto const& na : shapes) 
	{
		auto const nn = std::accumulate(na.begin(), na.end(), size_type{1} , std::multiplies<size_type>());
		auto a = std::vector<value_type>(nn);
		auto b = std::vector<value_type>(na.at(1),value_type{1});
		
		auto cm = std::vector<size_type>{1,2}; // column-major
		check_mtv_init(a,na,cm);		
		check_mtv_help(tlib::ttv::detail::gemv_col_blas<value_type,size_type>,a,b,cm,na);		
		
		auto rm = std::vector<size_type>{2,1}; // row-major		
		check_mtv_init(a,na,rm);
		check_mtv_help(tlib::ttv::detail::gemv_row_blas<value_type,size_type>,a,b,rm,na);
	}
}




#ifdef _OPENMP
// A BLAS call or an own kernel may open one team below the active level and that team none; otherwise the sgemv of
// AOCL-BLAS 4.2 opens teams of its own inside the team of its sgemm. libgomp reads a large limit back as 255, so the
// tests compare with the value read back.
TEST(BlasLevels, OneTeamBelowTheActiveLevel)
{
	auto const saved = omp_get_max_active_levels();
	omp_set_max_active_levels(8);
	auto const set = omp_get_max_active_levels();
	auto inner = 0, nested = 0;
	{
		auto const levels = tlib::ttv::detail::blas_levels{};
		EXPECT_EQ(omp_get_max_active_levels(), omp_get_active_level() + 1);
		#pragma omp parallel num_threads(2)
		if(omp_get_thread_num() == 0){
			inner = omp_get_num_threads();
			#pragma omp parallel num_threads(2)
			if(omp_get_thread_num() == 0)
				nested = omp_get_num_threads();
		}
	}
	EXPECT_EQ(inner, 2);
	EXPECT_EQ(nested, 1);
	EXPECT_EQ(omp_get_max_active_levels(), set);
	omp_set_max_active_levels(saved);
}

// Inside a parallel region of the caller the limit counts from the active level of each thread
TEST(BlasLevels, CountFromTheActiveLevel)
{
	auto const saved = omp_get_max_active_levels();
	omp_set_max_active_levels(8);
	auto const set = omp_get_max_active_levels();
	int inner[2] = {}, nested[2] = {}, restored[2] = {};
	#pragma omp parallel num_threads(2)
	{
		auto const t = omp_get_thread_num();
		{
			auto const levels = tlib::ttv::detail::blas_levels{};
			#pragma omp parallel num_threads(2)
			if(omp_get_thread_num() == 0){
				inner[t] = omp_get_num_threads();
				#pragma omp parallel num_threads(2)
				if(omp_get_thread_num() == 0)
					nested[t] = omp_get_num_threads();
			}
		}
		restored[t] = omp_get_max_active_levels();
	}
	for(auto t : {0, 1}){
		EXPECT_EQ(inner[t], 2);
		EXPECT_EQ(nested[t], 1);
		EXPECT_EQ(restored[t], set);
	}
	omp_set_max_active_levels(saved);
}

// The BLAS calls and the own kernels leave the limit of the caller as they found it
TEST(BlasLevels, KernelsRestoreTheLimit)
{
	auto const saved = omp_get_max_active_levels();
	omp_set_max_active_levels(8);
	auto const set = omp_get_max_active_levels();
	auto a = std::vector<double>(4, 1.0), b = std::vector<double>(2, 1.0), c = std::vector<double>(2, 0.0);
	auto const n = std::size_t{2};
	namespace d = tlib::ttv::detail;
	using fn = void(*)(double const*, double const*, double*, std::size_t, std::size_t, std::size_t);
	auto const par_row = [](double const* a, double const* b, double* c, std::size_t M, std::size_t N, std::size_t l){ d::gemv_row_parallel(a,b,c,M,N,l,2u); };
	auto const par_col = [](double const* a, double const* b, double* c, std::size_t M, std::size_t N, std::size_t l){ d::gemv_col_parallel(a,b,c,M,N,l,2u); };
	for(auto const f : {fn(par_row), fn(par_col), fn(d::gemv_row_blas<double, std::size_t>), fn(d::gemv_col_blas<double, std::size_t>)}){
		std::fill(c.begin(), c.end(), 0.0);
		f(a.data(), b.data(), c.data(), n, n, n);
		EXPECT_EQ(c[0], 2.0);
		EXPECT_EQ(omp_get_max_active_levels(), set);
	}
	d::dot_parallel(a.data(), b.data(), c.data(), n, 2u);
	EXPECT_EQ(c[0], 2.0);
	EXPECT_EQ(omp_get_max_active_levels(), set);
	omp_set_max_active_levels(saved);
}
#endif


// Every kernel overwrites c, as a BLAS with beta = 0 does: a NaN in c must not reach the result
TEST(MatrixTimesVector, KernelsOverwriteC)
{
	namespace d = tlib::ttv::detail;
	auto const nan = std::numeric_limits<double>::quiet_NaN();
	// 70 rows reach two blocks of 32 and a rest, 9 columns
	auto const M = std::size_t{70}, N = std::size_t{9};
	auto a = std::vector<double>(M*N);
	auto b = std::vector<double>(N);
	for(auto i = 0ul; i < a.size(); ++i) a[i] = double(i%13) - 5.0;
	for(auto i = 0ul; i < b.size(); ++i) b[i] = double(i) + 1.0;   // distinct values

	auto expected_col = std::vector<double>(M, 0.0), expected_row = std::vector<double>(N, 0.0);
	for(auto j = 0ul; j < N; ++j)
		for(auto i = 0ul; i < M; ++i)
			expected_col[i] += a[i+j*M]*b[j];
	auto const bm = std::vector<double>(M, 1.0);
	for(auto i = 0ul; i < N; ++i)
		for(auto j = 0ul; j < M; ++j)
			expected_row[i] += a[j+i*M]*bm[j];

	auto const check_col = [&](auto const& f){
		auto c = std::vector<double>(M, nan);
		f(a.data(), b.data(), c.data(), M, N, M);
		for(auto i = 0ul; i < M; ++i) EXPECT_EQ(c[i], expected_col[i]) << i;
	};
	check_col([](auto... x){ d::gemv_col(x...); });
	check_col([](auto... x){ d::gemv_col_parallel(x..., 3u); });
	check_col([](auto... x){ d::gemv_col_blas(x...); });

	auto const check_row = [&](auto const& f){
		auto c = std::vector<double>(N, nan);
		f(a.data(), bm.data(), c.data(), N, M, M);
		for(auto i = 0ul; i < N; ++i) EXPECT_EQ(c[i], expected_row[i]) << i;
	};
	check_row([](auto... x){ d::gemv_row(x...); });
	check_row([](auto... x){ d::gemv_row_parallel(x..., 3u); });
	check_row([](auto... x){ d::gemv_row_blas(x...); });

	auto s = nan;
	d::dot(a.data(), bm.data(), &s, M);
	EXPECT_FALSE(std::isnan(s));
	s = nan;
	d::dot_parallel(a.data(), bm.data(), &s, M, 3u);
	EXPECT_FALSE(std::isnan(s));
}

TEST(MatrixTimesVector, BlasIntegerOverflowThrows)
{
	if constexpr (sizeof(tlib::ttv::detail::blas_int) == 4){
		EXPECT_THROW(tlib::ttv::detail::to_blas_int(std::size_t{1} << 32), std::runtime_error);
		EXPECT_NO_THROW(tlib::ttv::detail::to_blas_int(std::size_t{1} << 20));
	}
	else
		SUCCEED();
}
