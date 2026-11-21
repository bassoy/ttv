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
		check_mtv_help(tlib::ttv::detail::gemv_col_parallel<value_type,size_type>,a,b,cm,na);		
		
		auto rm = std::vector<size_type>{2,1}; // row-major		
		check_mtv_init(a,na,rm);
		check_mtv_help(tlib::ttv::detail::gemv_row_parallel<value_type,size_type>,a,b,rm,na);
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
	for(auto const& f : {d::gemv_row_parallel<double, std::size_t>, d::gemv_col_parallel<double, std::size_t>,
	                     d::gemv_row_blas<double, std::size_t>, d::gemv_col_blas<double, std::size_t>}){
		std::fill(c.begin(), c.end(), 0.0);
		f(a.data(), b.data(), c.data(), n, n, n);
		EXPECT_EQ(c[0], 2.0);
		EXPECT_EQ(omp_get_max_active_levels(), set);
	}
	d::dot_parallel(a.data(), b.data(), c.data(), n);
	EXPECT_EQ(c[0], 2.0);
	EXPECT_EQ(omp_get_max_active_levels(), set);
	omp_set_max_active_levels(saved);
}
#endif
