import json
import re
import os
import time
from typing import List, Dict

# Librerías de LangChain
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.messages import HumanMessage
from dotenv import load_dotenv

load_dotenv()

class AIEngine:
    def __init__(self):
        # Verificar API Key
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError("GOOGLE_API_KEY no encontrada. Configúrala en el archivo .env")
        
        print(f"[AIEngine] Inicializando con API Key: {api_key[:10]}...")
        
        # Configurar embeddings
        self.embeddings = GoogleGenerativeAIEmbeddings(
            model="models/embedding-001",
            google_api_key=api_key
        )
        

    
        self.llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",  
            temperature=0.2,
            google_api_key=api_key,
            max_output_tokens=2000
        )
        
        self.vectorstore = None
        self.questions = []
        self.full_text_context = ""
        self.document_name = ""

    def _clean_json(self, text: str) -> str:
        """Limpia la respuesta de la IA para obtener solo el JSON"""
        text = re.sub(r"```json\s*|\s*```", "", text).strip()
        start = text.find("{")
        end = text.rfind("}") + 1
        if start != -1 and end != 0:
            return text[start:end]
        return text

    def process_pdf(self, pdf_path: str):
        """Procesa el PDF y crea el vectorstore"""
        print("[1/3] Cargando PDF...")
        
        # Verificar si el archivo existe
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"Archivo no encontrado: {pdf_path}")
        
        # Extraer nombre del documento
        self.document_name = os.path.basename(pdf_path)
        print(f"Documento: {self.document_name}")
        
        # Cargar documento
        loader = PyPDFLoader(pdf_path)
        docs = loader.load()
        
        # Extraer texto completo
        self.full_text_context = "\n".join([d.page_content for d in docs])
        print(f"Texto extraído: {len(self.full_text_context)} caracteres, {len(docs)} páginas")
        
        # Configurar splitter
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=2000, 
            chunk_overlap=200
        )
        chunks = splitter.split_documents(docs)
        total_chunks = len(chunks)
        
        print(f"[2/3] Vectorizando {total_chunks} fragmentos...")
        
        # Procesar en lotes con delays
        batch_size = 5
        self.vectorstore = None
        
        for i in range(0, total_chunks, batch_size):
            batch_end = min(i + batch_size, total_chunks)
            batch = chunks[i:batch_end]
            
            print(f"   Lote {i//batch_size + 1}/{(total_chunks + batch_size - 1)//batch_size}")
            
            try:
                if self.vectorstore is None:
                    self.vectorstore = FAISS.from_documents(batch, self.embeddings)
                else:
                    self.vectorstore.add_documents(batch)
                
                # Pausa entre lotes
                if batch_end < total_chunks:
                    time.sleep(3)
                    
            except Exception as e:
                print(f"Error en lote {i//batch_size + 1}: {str(e)[:100]}")
                time.sleep(5)
                continue
        
        print("[✅] PDF procesado exitosamente")

    def generate_questions(self) -> List[Dict]:
        """Genera preguntas basadas en el texto del PDF"""
        if not self.full_text_context:
            raise ValueError("Primero debe procesar un PDF")
        
        # Limitar contexto para no exceder tokens
        safe_context = self.full_text_context[:40000]
        
        prompt = f"""
        Actúa como un profesor. Basándote EXCLUSIVAMENTE en el siguiente texto:
        
        --- INICIO TEXTO ---
        {safe_context}
        --- FIN TEXTO ---

        Genera EXACTAMENTE 5 preguntas de los concepteos generales del texto.
        
        Devuelve SOLO un JSON válido con esta estructura:
        {{
          "questions": [
            {{"id": 1, "question": "¿Pregunta 1 completa y bien formulada?"}},
            {{"id": 2, "question": "¿Pregunta 2 completa y bien formulada?"}},
            {{"id": 3, "question": "¿Pregunta 3 completa y bien formulada?"}},
            {{"id": 4, "question": "¿Pregunta 4 completa y bien formulada?"}},
            {{"id": 5, "question": "¿Pregunta 5 completa y bien formulada?"}}
          ]
        }}
        """
        
        print("[3/3] Generando preguntas con IA...")
        
        try:
            response = self.llm.invoke([HumanMessage(content=prompt)])
            response_text = response.content
            print(f"Respuesta IA recibida ({len(response_text)} caracteres)")
            
            # Limpiar y parsear JSON
            clean_json = self._clean_json(response_text)
            data = json.loads(clean_json)
            
            # Validar estructura
            if "questions" in data and isinstance(data["questions"], list):
                self.questions = data["questions"]
                print(f"[✅] {len(self.questions)} preguntas generadas exitosamente")
                return self.questions
            else:
                print("[❌] Estructura JSON inválida")
                return []
                
        except json.JSONDecodeError as e:
            print(f"[❌] Error parseando JSON: {e}")
            print(f"Contenido recibido (primeros 200 chars): {response_text[:200]}...")
            return []
        except Exception as e:
            print(f"[❌] Error generando preguntas: {e}")
            return []

    def evaluate_answers(self, user_answers: Dict) -> str:
        """Evalúa las respuestas del usuario y genera reporte con calificación final"""
        if not self.questions:
            return "# ❌ Error: No hay preguntas generadas"
        
        print("[📝] Evaluando respuestas del examen...")
        
        # Encabezado del reporte
        report = f"""# 📊 Resultados del Examen
**Documento:** {self.document_name}  
**Total de preguntas:** {len(self.questions)}

---
"""
        scores = []  # Para almacenar puntuaciones
        total_possible = len(self.questions) * 10  # Máximo puntaje posible
        
        # Procesar cada pregunta
        for idx, question in enumerate(self.questions, 1):
            q_id = question['id']
            q_text = question['question']
            user_answer = user_answers.get(q_id, "").strip()
            
            # Determinar si respondió
            has_answer = bool(user_answer and user_answer.lower() not in 
                            ["", "sin respuesta", "no sé", "no se"])
            
            # Buscar contexto relevante para evaluación
            context = ""
            if self.vectorstore:
                try:
                    docs = self.vectorstore.similarity_search(q_text, k=2)
                    context = "\n".join(d.page_content for d in docs)
                except Exception as e:
                    context = f"[Error obteniendo contexto: {str(e)[:100]}]"
            
            # Prompt para evaluación con puntuación
            evaluation_prompt = f"""Evalúa la siguiente respuesta de examen:

PREGUNTA: {q_text}
CONTEXTO RELEVANTE (solo para evaluación): {context[:1000]}
RESPUESTA DEL ESTUDIANTE: {user_answer if has_answer else "NO RESPONDIÓ"}

INSTRUCCIONES:
1. Asigna una puntuación de 0 a 10 (solo el número)
2. Considera: exactitud, completitud y relevancia
3. Si no hay respuesta: 0 puntos
4. Si es parcialmente correcta: 3-7 puntos
5. Si es completamente correcta: 8-10 puntos
6. Da una breve explicación
7. Si es incorrecta, sugiere la respuesta correcta

Responde con este formato EXACTO:
PUNTUACIÓN: [número 0-10]
EXPLICACIÓN: [tu explicación aquí]
"""
            
            try:
                response = self.llm.invoke([HumanMessage(content=evaluation_prompt)])
                eval_text = response.content
                
                # Extraer puntuación del texto
                score = 0
                for line in eval_text.split('\n'):
                    if line.strip().lower().startswith('puntuación:'):
                        try:
                            score_str = line.split(':')[1].strip()
                            # Extraer primer número encontrado
                            import re
                            numbers = re.findall(r'\d+', score_str)
                            if numbers:
                                score = min(10, max(0, int(numbers[0])))
                        except:
                            score = 0
                        break
                
                scores.append(score)
                
                # Agregar al reporte
                report += f"### ❓ Pregunta {idx}: {q_text}\n\n"
                report += f"**👤 Tu respuesta:** {user_answer if has_answer else '*No respondida*'}\n\n"
                report += f"**📝 Evaluación:**\n{eval_text}\n\n"
                report += f"**✅ Puntuación obtenida:** **{score}/10**\n\n"
                report += "---\n"
                
                print(f"  Pregunta {idx}: {score}/10 puntos")
                
            except Exception as e:
                print(f"Error evaluando pregunta {idx}: {e}")
                scores.append(0)
                report += f"### ❓ Pregunta {idx}: {q_text}\n\n"
                report += f"**👤 Tu respuesta:** {user_answer}\n\n"
                report += f"**❌ Error en evaluación:** No se pudo evaluar esta respuesta.\n\n"
                report += "---\n"
        
        # --- CALCULAR CALIFICACIÓN FINAL ---
        total_score = sum(scores)
        average_score = total_score / len(scores) if scores else 0
        percentage = (total_score / total_possible) * 100
        
        # Determinar nota conceptual
        if percentage >= 90:
            grade = "A (Excelente) 🏆"
            grade_color = "green"
        elif percentage >= 80:
            grade = "B (Muy Bueno) 👍"
            grade_color = "lightgreen"
        elif percentage >= 70:
            grade = "C (Bueno) ✅"
            grade_color = "yellow"
        elif percentage >= 60:
            grade = "D (Aprobado) 📘"
            grade_color = "orange"
        else:
            grade = "F (Reprobado) 📚"
            grade_color = "red"
        
        # --- RESUMEN FINAL ---
        report += f"""



| **Puntuación Total** | **{total_score}/{total_possible}** |
| **Porcentaje** | **{percentage:.1f}%** |
| **Promedio por Pregunta** | **{average_score:.1f}/10** |
| **Preguntas Respondidas** | {len([s for s in scores if s > 0])}/{len(self.questions)} |


### 📈 Desglose de Puntuaciones:
"""
        
        # Listar puntuaciones por pregunta
        for idx, score in enumerate(scores, 1):
            report += f"- Pregunta {idx}: {score}/10\n"
        
        # Mensaje final basado en desempeño
        report += f"\n---\n\n"
        if percentage >= 70:
            report += "¡Felicidades! 🎉 Has demostrado un buen entendimiento del material.\n"
        else:
            report += "💡 Te sugerimos revisar el material y volver a intentarlo. ¡Puedes mejorar!\n"
        
        print(f"[✅] Evaluación completada: {total_score}/{total_possible} puntos ({percentage:.1f}%)")
        return report