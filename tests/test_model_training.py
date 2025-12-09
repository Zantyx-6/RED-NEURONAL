import unittest
from unittest.mock import patch, MagicMock
import numpy as np
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.model.neural_net import construir_modelo
from src.model.train import Entrenador
from src.model.predict import Predictor

class TestConstruccionModelo(unittest.TestCase):
    
    def test_modelo_creado(self):
        modelo = construir_modelo((10,))
        self.assertIsNotNone(modelo)
    
    def test_modelo_capas(self):
        modelo = construir_modelo((10,))
        self.assertEqual(len(modelo.layers), 5)
    
    def test_modelo_salida(self):
        modelo = construir_modelo((10,))
        self.assertEqual(modelo.output_shape, (None, 1))
    
    def test_modelo_compilado(self):
        modelo = construir_modelo((10,))
        self.assertEqual(modelo.loss, 'mse')

class TestEntrenador(unittest.TestCase):
    
    def setUp(self):
        self.modelo = construir_modelo((10,))
        np.random.seed(42)
        self.X_ent = np.random.rand(100, 10)
        self.y_ent = np.random.rand(100)
        self.X_val = np.random.rand(20, 10)
        self.y_val = np.random.rand(20)
    
    def test_entrenamiento_ejecuta(self):
        entrenador = Entrenador(self.modelo)
        historial = entrenador.entrenar(
            self.X_ent, self.y_ent,
            self.X_val, self.y_val,
            epocas=2,
            tamano_lote=16
        )
        self.assertIsNotNone(historial)
    
    def test_entrenamiento_historial(self):
        entrenador = Entrenador(self.modelo)
        historial = entrenador.entrenar(
            self.X_ent, self.y_ent,
            self.X_val, self.y_val,
            epocas=3,
            tamano_lote=16
        )
        self.assertIn('loss', historial.history)
        self.assertIn('val_loss', historial.history)
        self.assertEqual(len(historial.history['loss']), 3)
    
    def test_perdida_disminuye(self):
        entrenador = Entrenador(self.modelo)
        historial = entrenador.entrenar(
            self.X_ent, self.y_ent,
            self.X_val, self.y_val,
            epocas=5,
            tamano_lote=16
        )
        self.assertLess(historial.history['loss'][-1], historial.history['loss'][0])

class TestPredictor(unittest.TestCase):
    
    def setUp(self):
        self.modelo = construir_modelo((10,))
        np.random.seed(42)
        X = np.random.rand(50, 10)
        y = np.random.rand(50)
        self.modelo.fit(X, y, epochs=1, verbose=0)
    
    def test_prediccion_forma(self):
        predictor = Predictor(modelo=self.modelo)
        muestra = np.random.rand(1, 10)
        prediccion = predictor.predecir(muestra)
        self.assertEqual(prediccion.shape, (1, 1))
    
    def test_prediccion_lote(self):
        predictor = Predictor(modelo=self.modelo)
        muestras = np.random.rand(5, 10)
        predicciones = predictor.predecir(muestras)
        self.assertEqual(predicciones.shape, (5, 1))

if __name__ == "__main__":
    unittest.main()
