import unittest
import numpy as np
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.preprocess import ProcesadorDatos

class TestProcesadorDatos(unittest.TestCase):
    
    def setUp(self):
        self.procesador = ProcesadorDatos(longitud_secuencia=5)
        self.datos = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    
    def test_ajustar_transformar_forma(self):
        escalados = self.procesador.ajustar_transformar(self.datos)
        self.assertEqual(escalados.shape, (10, 1))
    
    def test_ajustar_transformar_rango(self):
        escalados = self.procesador.ajustar_transformar(self.datos)
        self.assertAlmostEqual(escalados.min(), 0.0, places=5)
        self.assertAlmostEqual(escalados.max(), 1.0, places=5)
    
    def test_transformar_inverso(self):
        escalados = self.procesador.ajustar_transformar(self.datos)
        recuperados = self.procesador.transformar_inverso(escalados)
        np.testing.assert_array_almost_equal(recuperados.flatten(), self.datos, decimal=5)
    
    def test_crear_secuencias_forma(self):
        escalados = self.procesador.ajustar_transformar(self.datos)
        X, y = self.procesador.crear_secuencias(escalados)
        self.assertEqual(X.shape[0], 5)
        self.assertEqual(X.shape[1], 5)
        self.assertEqual(y.shape[0], 5)
    
    def test_crear_secuencias_valores(self):
        datos_simple = np.arange(10)
        escalados = self.procesador.ajustar_transformar(datos_simple)
        X, y = self.procesador.crear_secuencias(escalados)
        self.assertEqual(len(X), len(datos_simple) - self.procesador.longitud_secuencia)
    
    def test_longitud_secuencia_personalizada(self):
        procesador_custom = ProcesadorDatos(longitud_secuencia=3)
        datos = np.arange(20)
        escalados = procesador_custom.ajustar_transformar(datos)
        X, y = procesador_custom.crear_secuencias(escalados)
        self.assertEqual(X.shape[1], 3)
        self.assertEqual(len(X), 17)

if __name__ == "__main__":
    unittest.main()
