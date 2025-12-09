import unittest
from unittest.mock import patch, MagicMock
import pandas as pd
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.api_client import ClienteAPI

class TestClienteAPI(unittest.TestCase):
    
    def setUp(self):
        self.cliente = ClienteAPI(moneda_base="USD", moneda_destino="EUR")
    
    @patch('src.data.api_client.requests.get')
    def test_obtener_tasa_actual_exito(self, mock_get):
        mock_respuesta = MagicMock()
        mock_respuesta.json.return_value = {"rates": {"EUR": 0.85}}
        mock_respuesta.raise_for_status = MagicMock()
        mock_get.return_value = mock_respuesta
        
        tasa = self.cliente.obtener_tasa_actual()
        self.assertEqual(tasa, 0.85)
        mock_get.assert_called_once()
    
    @patch('src.data.api_client.requests.get')
    def test_obtener_tasa_actual_error_conexion(self, mock_get):
        mock_get.side_effect = Exception("Error de conexión")
        tasa = self.cliente.obtener_tasa_actual()
        self.assertIsNone(tasa)
    
    @patch('src.data.api_client.requests.get')
    def test_obtener_tasa_actual_respuesta_invalida(self, mock_get):
        mock_respuesta = MagicMock()
        mock_respuesta.json.return_value = {"error": "invalid"}
        mock_respuesta.raise_for_status = MagicMock()
        mock_get.return_value = mock_respuesta
        
        tasa = self.cliente.obtener_tasa_actual()
        self.assertIsNone(tasa)
    
    def test_obtener_datos_historicos_estructura(self):
        df = self.cliente.obtener_datos_historicos(dias=10)
        self.assertIsInstance(df, pd.DataFrame)
        self.assertIn("fecha", df.columns)
        self.assertIn("tasa", df.columns)
    
    def test_obtener_datos_historicos_longitud(self):
        df = self.cliente.obtener_datos_historicos(dias=30)
        self.assertGreater(len(df), 20)
    
    def test_obtener_datos_historicos_valores_positivos(self):
        df = self.cliente.obtener_datos_historicos(dias=10)
        self.assertTrue((df['tasa'] > 0).all())
    
    def test_cliente_monedas_personalizadas(self):
        cliente = ClienteAPI(moneda_base="EUR", moneda_destino="GBP")
        self.assertEqual(cliente.moneda_base, "EUR")
        self.assertEqual(cliente.moneda_destino, "GBP")

if __name__ == "__main__":
    unittest.main()
