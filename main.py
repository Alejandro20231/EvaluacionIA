import flet as ft
import asyncio
import os
from ai_engine import AIEngine

async def main(page: ft.Page):
    page.title = "Evaluación IA"
    page.theme_mode = ft.ThemeMode.DARK
    page.bgcolor = "#0F172A"
    page.window_width = 1000
    page.window_height = 800
    page.padding = 20
    page.scroll = ft.ScrollMode.AUTO

    # Inicializar Motor IA
    ai = AIEngine()
    user_answers = {}

    # --- VISTAS ---

    async def show_upload_view():
        page.clean()
        
        status_text = ft.Text("Esperando archivo...", color=ft.Colors.BLUE_200)
        spinner = ft.ProgressRing(visible=False)

        async def on_file_picked(e: ft.FilePickerResultEvent):
            if not e.files: 
                return
            
            upload_btn.disabled = True
            spinner.visible = True
            status_text.value = "⏳ Procesando PDF (Lento para evitar errores)..."
            page.update()

            try:
                # Tareas pesadas en hilos separados
                await asyncio.to_thread(ai.process_pdf, e.files[0].path)
                
                status_text.value = "🤖 Generando preguntas..."
                page.update()
                
                await asyncio.to_thread(ai.generate_questions)
                
                await show_quiz_view()

            except Exception as ex:
                status_text.value = f"❌ Error: {ex}"
                status_text.color = "red"
                upload_btn.disabled = False
                spinner.visible = False
                page.update()

        picker = ft.FilePicker(on_result=on_file_picked)
        page.overlay.append(picker)

        upload_btn = ft.ElevatedButton(
            content=ft.Column([
                ft.Icon(ft.Icons.CLOUD_UPLOAD, size=50, color=ft.Colors.BLUE_400),
                ft.Text("SUBIR PDF", weight="bold")
            ], alignment=ft.MainAxisAlignment.CENTER, horizontal_alignment=ft.CrossAxisAlignment.CENTER),
            on_click=lambda _: picker.pick_files(allowed_extensions=["pdf"]),
            width=300,
            height=200,
            style=ft.ButtonStyle(
                bgcolor={ft.ControlState.DEFAULT: "#1E293B"},
                shape=ft.RoundedRectangleBorder(radius=15),
            )
        )

        page.add(
            ft.Container(
                content=ft.Column([
                    ft.Text("Evaluación IA", 
                           size=36, 
                           weight=ft.FontWeight.W_700, 
                           color="white"),
                    upload_btn,
                    spinner,
                    status_text
                ], 
                alignment=ft.MainAxisAlignment.CENTER,
                horizontal_alignment=ft.CrossAxisAlignment.CENTER,
                spacing=30
                ),
                alignment=ft.alignment.center,
                expand=True
            )
        )
        page.update()

    async def show_quiz_view():
        page.clean()
        user_answers.clear()
        inputs = []

        for q in ai.questions:
            field = ft.TextField(
                label=q['question'], 
                multiline=True, 
                min_lines=3,
                max_lines=5,
                bgcolor="#1E293B", 
                border_color="#334155",
                border_radius=10,
                label_style=ft.TextStyle(color="white"),
                text_style=ft.TextStyle(color="white"),
                expand=True
            )
            inputs.append((q['id'], field))

        async def submit(e):
            for qid, field in inputs:
                user_answers[qid] = field.value
            
            page.clean()
            page.add(ft.Text("Calificando...", size=20, color="white"))
            page.update()
            
            try:
                report = await asyncio.to_thread(ai.evaluate_answers, user_answers)
                
                page.clean()
                page.add(
                    ft.Column([
                        ft.Markdown(
                            report, 
                            extension_set="github-web", 
                            code_theme="dark", 
                            selectable=True,
                            expand=True
                        ),
                        ft.ElevatedButton(
                            "Reiniciar", 
                            on_click=lambda _: show_upload_view(),
                            bgcolor=ft.Colors.BLUE_600, 
                            color="white"
                        )
                    ], 
                    scroll=ft.ScrollMode.AUTO,
                    expand=True
                    )
                )
                page.update()
                
            except Exception as ex:
                page.clean()
                page.add(ft.Text(f"Error al evaluar: {ex}", color="red", size=20))
                page.add(
                    ft.ElevatedButton(
                        "Volver", 
                        on_click=lambda _: show_upload_view(),
                        bgcolor=ft.Colors.BLUE_600, 
                        color="white"
                    )
                )
                page.update()

        # Contenedor principal con scroll
        main_column = ft.Column([
            ft.Text("Examen", size=25, weight="bold", color="white"),
            *[i[1] for i in inputs],
            ft.Row([
                ft.ElevatedButton(
                    "Evaluar", 
                    on_click=submit, 
                    bgcolor=ft.Colors.BLUE_600, 
                    color="white",
                    width=200,
                    height=50
                )
            ], alignment=ft.MainAxisAlignment.CENTER)
        ], 
        spacing=15,
        scroll=ft.ScrollMode.AUTO,
        expand=True
        )

        page.add(
            ft.Container(
                content=main_column,
                expand=True,
                padding=20
            )
        )
        page.update()

    await show_upload_view()

if __name__ == "__main__":
    ft.app(target=main)