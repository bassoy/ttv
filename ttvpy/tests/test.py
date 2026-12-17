import unittest
import numpy as np
import ttvpy as tp

class TestTTV(unittest.TestCase):
  
  def test_ttv_mode1(self):
    A = np.arange(3*2*4, dtype=np.float64).reshape(3, 2, 4)
    b = np.arange(3, dtype=np.float64)
    D = np.einsum("ijk,i->jk", A, b)
    C = tp.ttv(1, A, b)
    self.assertTrue(np.all(C==D))
 
  def test_ttv_mode2(self):
    A = np.arange(3*2*4, dtype=np.float64).reshape(3, 2, 4)
    b = np.arange(2, dtype=np.float64)
    D = np.einsum("ijk,j->ik", A, b)
    C = tp.ttv(2, A, b)
    self.assertTrue(np.all(C==D))


  def test_ttv_mode3(self):
    A = np.arange(3*2*4, dtype=np.float64).reshape(3, 2, 4)
    b = np.arange(4, dtype=np.float64)
    D = np.einsum("ijk,k->ij", A, b)
    C = tp.ttv(3, A, b)
    self.assertTrue(np.all(C==D))


class TestViews(unittest.TestCase):

  def test_cut_views_match_einsum(self):
    rng = np.random.default_rng(1)
    big = rng.standard_normal((6, 5, 9))
    for view in [big[1:5], big[:, 1:4], big[:, :, :7], big[2:6, 1:3, 2:8]]:
      for q in [1, 2, 3]:
        b = rng.standard_normal(view.shape[q-1])
        D = np.einsum(["ijk,i->jk", "ijk,j->ik", "ijk,k->ij"][q-1], view, b)
        C = tp.ttv(q, view, b)
        self.assertTrue(np.allclose(C, D))

  def test_not_contiguous_views_raise(self):
    A = np.arange(4*6*8, dtype=np.float64).reshape(4, 6, 8)
    for view in [A[:, :, ::2], A[:, :, ::-1], A.transpose(2, 1, 0), np.asfortranarray(A)]:
      b = np.ones(view.shape[0])
      with self.assertRaises(Exception):
        tp.ttv(1, view, b)

  def test_strided_vector_raises(self):
    A = np.ones((3, 4, 5))
    with self.assertRaises(Exception):
      tp.ttv(2, A, np.ones(8)[::2])

  def test_result_does_not_depend_on_old_memory(self):
    A = np.ones((70, 3, 3))
    for _ in range(5):
      self.assertTrue(np.all(tp.ttv(1, A, np.ones(70)) == 70.0))


class TestqTTV(unittest.TestCase): 
  
  def test_ttvs_mode1(self):
    A  = np.arange(3*2*4*5, dtype=np.float64).reshape(3, 2, 4, 5)
    B = [np.arange(2, dtype=np.float64), np.arange(4, dtype=np.float64), np.arange(5, dtype=np.float64)]
    D  = np.einsum("ijkl,j->ikl", A, B[0])
    D  = np.einsum("ikl,k->il"  , D, B[1])
    D  = np.einsum("il,l->i"    , D, B[2])
    for order in ["forward", "backward", "optimal"] :
      C = tp.ttvs(1, A, B, order)
      self.assertTrue(np.all(C==D))
      
    A  = np.arange(5*5*5*5, dtype=np.float64).reshape(5, 5, 5, 5)
    B = [np.arange(5, dtype=np.float64), np.arange(5, dtype=np.float64), np.arange(5, dtype=np.float64)]
    D  = np.einsum("ijkl,j->ikl", A, B[0])
    D  = np.einsum("ikl,k->il"  , D, B[1])
    D  = np.einsum("il,l->i"    , D, B[2])
    for order in ["forward", "backward", "optimal"] :
      C = tp.ttvs(1, A, B, order)
      self.assertTrue(np.all(C==D))        
 
  def test_ttvs_mode2(self):
    A  = np.arange(3*2*4*5, dtype=np.float64).reshape(3, 2, 4, 5)
    B = [np.arange(3, dtype=np.float64), np.arange(4, dtype=np.float64), np.arange(5, dtype=np.float64)]
    D  = np.einsum("ijkl,i->jkl", A, B[0])
    D  = np.einsum("jkl,k->jl"  , D, B[1])
    D  = np.einsum("jl,l->j"    , D, B[2])
    for order in ["forward", "backward", "optimal"] :
      C = tp.ttvs(2, A, B, order)
      self.assertTrue(np.all(C==D))  

  def test_ttvs_mode3(self):
    A  = np.arange(3*2*4*5, dtype=np.float64).reshape(3, 2, 4, 5)
    B = [np.arange(3, dtype=np.float64), np.arange(2, dtype=np.float64), np.arange(5, dtype=np.float64)]
    D  = np.einsum("ijkl,i->jkl", A, B[0])
    D  = np.einsum("jkl,j->kl"  , D, B[1])
    D  = np.einsum("kl,l->k"    , D, B[2])
    for order in ["forward", "backward", "optimal"] :
      C = tp.ttvs(3, A, B, order)
      self.assertTrue(np.all(C==D))  

    
  def test_ttvs_mode4(self):
    A  = np.arange(3*2*4*5, dtype=np.float64).reshape(3, 2, 4, 5)
    B = [np.arange(3, dtype=np.float64), np.arange(2, dtype=np.float64), np.arange(4, dtype=np.float64)]
    D  = np.einsum("ijkl,i->jkl", A, B[0])
    D  = np.einsum("jkl,j->kl"  , D, B[1])
    D  = np.einsum("kl,k->l"    , D, B[2])
    for order in ["forward", "backward", "optimal"] :
      C = tp.ttvs(4, A, B, order)
      self.assertTrue(np.all(C==D))     
    
    
if __name__ == '__main__':
    unittest.main()
    
    



