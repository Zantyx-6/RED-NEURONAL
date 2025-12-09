import unittest
import numpy as np
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.loader import CargadorDatos
from src.model.neural_net import construir_modelo
from src.model.train import Entrenador
from src.model.predict import Predictor

class TestIntegracionPipelineCompleto(unittest.TestCase):
    
    @classmethod
    def setUpClass(cls):
        cls.cargador = CargadorDatos(longitud_secuencia=10, tamano_prueba=0.2)
        (cls.X_ent, cls.y_ent), (cls.X_pru, cls.y_pru), cls.procesador = cls.cargador.obtener_datos()
        cls.modelo = construir_modelo((cls.X_ent.shape[1],))
    
    def test_01_carga_datos(self):
        self.assertGreater(len(self.X_ent), 0)
        self.assertGreater(len(self.X_pru), 0)
        self.assertEqual(self.X_ent.shape[1], 10)
    
    def test_02_entrenamiento_modelo(self):
        entrenador = Entrenador(self.modelo)
        historial = entrenador.entrenar(
            self.X_ent[:100], self.y_ent[:100],
            self.X_pru[:20], self.y_pru[:20],
            epocas=3,
            tamano_lote=16
        )
        self.assertIn('loss', historial.history)
        self.assertLess(historial.history['loss'][-1], historial.history['loss'][0])
    
    def test_03_prediccion_funcional(self):
        predictor = Predictor(modelo=self.modelo)
        ultima_secuencia = self.X_pru[-1]
        prediccion = predictor.predecir_siguiente(ultima_secuencia, self.procesador)
        self.assertIsInstance(prediccion, (float, np.floating))
        self.assertGreater(prediccion, 0)
    
    def test_04_pipeline_completo(self):
        cargador = CargadorDatos(longitud_secuencia=5, tamano_prueba=0.1)
        (X_e, y_e), (X_p, y_p), proc = cargador.obtener_datos()
        
        modelo = construir_modelo((X_e.shape[1],))
        
        entrenador = Entrenador(modelo)
        historial = entrenador.entrenar(X_e[:50], y_e[:50], X_p[:10], y_p[:10], epocas=2, tamano_lote=8)
        
        predictor = Predictor(modelo=modelo)
        prediccion = predictor.predecir_siguiente(X_p[-1], proc)
        
        self.assertIsNotNone(prediccion)
        self.assertGreater(prediccion, 0)

class TestIntegracionDatos(unittest.TestCase):
    
    def test_flujo_datos_preprocesamiento(self):
        cargador = CargadorDatos(longitud_secuencia=20, tamano_prueba=0.3)
        (X_ent, y_ent), (X_pru, y_pru), procesador = cargador.obtener_datos()
        
        self.assertEqual(X_ent.shape[1], 20)
        self.assertEqual(X_pru.shape[1], 20)
        
        total = len(X_ent) + len(X_pru)
        ratio_prueba = len(X_pru) / total
        self.assertAlmostEqual(ratio_prueba, 0.3, delta=0.05)

if __name__ == "__main__":
    unittest.main(verbosity=2)
