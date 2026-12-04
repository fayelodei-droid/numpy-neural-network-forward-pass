import unittest
import numpy as np
from neural_network import (validate_network_inputs, dense_layer, relu, softmax,
                            predict_classes, forward_pass)

class TestNeuralNetwork(unittest.TestCase):
    def setUp(self):
        self.args = [np.array(a, dtype=float) for a in (
            [[1,2,3,4],[2,1,4,3],[3,2,1,5]],
            [[.2,-.3,.5],[.4,.1,-.2],[-.5,.6,.3],[.1,-.4,.2]],
            [.1,.2,-.1], [[.3,-.2],[.5,.4],[-.1,.6]], [.1,-.1])]

    def invalid(self, index, value, message):
        args = self.args.copy()
        args[index] = value
        with self.assertRaisesRegex(ValueError, message):
            validate_network_inputs(*args)

    def test_conversion(self):
        result = validate_network_inputs(*(a.tolist() for a in self.args))
        self.assertEqual(len(result), 5)
        for actual, expected in zip(result, self.args):
            self.assertEqual(actual.dtype, np.dtype(float))
            np.testing.assert_array_equal(actual, expected)

    def test_matrix_ndim(self):
        for i in (0,1,3):
            with self.subTest(i=i):
                self.invalid(i, [1,2], 'X and weight matrices must be two-dimensional')

    def test_bias_ndim(self):
        for i in (2,4):
            with self.subTest(i=i):
                self.invalid(i, [[1,2]], 'Bias vectors must be one-dimensional')

    def test_empty(self):
        for i,a in enumerate(self.args):
            with self.subTest(i=i):
                self.invalid(i, np.empty((0,)*a.ndim), 'Inputs must not be empty')

    def test_nonfinite(self):
        for i,a in enumerate(self.args):
            for value in (np.nan,np.inf,-np.inf):
                with self.subTest(i=i,value=value):
                    bad=a.copy(); bad.flat[0]=value
                    self.invalid(i,bad,'Inputs must contain finite values')

    def test_input_dimensions(self):
        self.invalid(0,np.ones((3,5)),'Incompatible input dimensions')

    def test_hidden_bias(self):
        self.invalid(2,np.ones(4),'Incompatible hidden bias dimensions')

    def test_hidden_layer(self):
        self.invalid(3,np.ones((4,2)),'Incompatible hidden layer dimensions')

    def test_output_bias(self):
        self.invalid(4,np.ones(3),'Incompatible output bias dimensions')

    def test_dense(self):
        X,W,b,*_=self.args
        np.testing.assert_allclose(dense_layer(X,W,b),[[0,.3,1.7],[-.8,.9,2.5],[1.5,-1.9,2.3]],atol=1e-12)

    def test_relu(self):
        z=np.array([[-2,0,3],[4,-1,2]])
        np.testing.assert_array_equal(relu(z),[[0,0,3],[4,0,2]])
        np.testing.assert_array_equal(z,[[-2,0,3],[4,-1,2]])

    def test_softmax(self):
        z=np.array([[2.,1.,0.],[1.,3.,2.]])
        p=softmax(z)
        np.testing.assert_allclose(p,[[.66524096,.24472847,.09003057],[.09003057,.66524096,.24472847]],atol=1e-8)
        np.testing.assert_allclose(p.sum(axis=1),1)
        self.assertEqual(p.shape,z.shape)

    def test_softmax_stability(self):
        z=np.array([[1000.,1001.,1002.],[-1002.,-1001.,-1000.]])
        with np.errstate(over='raise',invalid='raise',divide='raise'):
            p=softmax(z)
        self.assertTrue(np.isfinite(p).all())
        np.testing.assert_allclose(p,[[.09003057,.24472847,.66524096]]*2,atol=1e-8)

    def test_predictions(self):
        p=np.array([[.8,.2],[.3,.7],[.5,.5]])
        r=predict_classes(p)
        self.assertEqual(set(r),{'predictions','confidence'})
        np.testing.assert_array_equal(r['predictions'],[0,1,0])
        np.testing.assert_allclose(r['confidence'],[.8,.7,.5])

    def test_forward_values(self):
        r=forward_pass(*self.args)
        self.assertEqual(set(r),{'input_shape','hidden_linear_output','hidden_activation','logits','probabilities','predictions','confidence','output_shape'})
        self.assertEqual(r['input_shape'],(3,4)); self.assertEqual(r['output_shape'],(3,2))
        np.testing.assert_allclose(r['hidden_linear_output'],[[0,.3,1.7],[-.8,.9,2.5],[1.5,-1.9,2.3]],atol=1e-12)
        np.testing.assert_allclose(r['hidden_activation'],[[0,.3,1.7],[0,.9,2.5],[1.5,0,2.3]],atol=1e-12)
        np.testing.assert_allclose(r['logits'],[[.08,1.04],[.3,1.76],[.32,.98]],atol=1e-12)
        np.testing.assert_allclose(r['probabilities'],[[.27687819,.72312181],[.18846733,.81153267],[.34073961,.65926039]],atol=1e-8)
        np.testing.assert_array_equal(r['predictions'],[1,1,1])
        np.testing.assert_allclose(r['confidence'],[.72312181,.81153267,.65926039],atol=1e-8)

    def test_forward_lists(self):
        r=forward_pass(*(a.tolist() for a in self.args))
        np.testing.assert_array_equal(r['predictions'],[1,1,1])

    def test_forward_no_mutation(self):
        copies=[a.copy() for a in self.args]
        forward_pass(*self.args)
        for actual, expected in zip(self.args,copies):
            np.testing.assert_array_equal(actual,expected)

    def test_forward_invalid(self):
        args=self.args.copy(); args[0]=np.ones((3,5))
        with self.assertRaisesRegex(ValueError,'Incompatible input dimensions'):
            forward_pass(*args)

if __name__ == '__main__':
    unittest.main(verbosity=2)
