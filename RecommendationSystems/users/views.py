import os
from django.shortcuts import render, redirect
from django.contrib import messages
from django.core.files.storage import FileSystemStorage
from django.contrib.auth.decorators import login_required
from django.http import HttpResponse
from django.views.decorators.csrf import csrf_exempt
from xhtml2pdf import pisa
from django.template.loader import get_template
from google import genai
from pydantic import BaseModel, Field
from typing import List, Optional
from .models import UserRegistrationModel
from users.forms import UserRegistrationForm

# ✅ Gemini API Key
genai.configure(api_key="REDACTED_REVOKED_GOOGLE_API_KEY")

client = genai.Client(api_key="REDACTED_REVOKED_GOOGLE_API_KEY")


# ✅ Pydantic Schemas for Structured Output

class GenerateResponse(BaseModel):
    """Response schema for generate task - synthetic user-item interaction data"""
    task_type: str = Field(description="Type of task, should be 'generate'")
    synthetic_data: str = Field(description="Generated synthetic user-item interaction data using GANs/VAEs")
    users_generated: Optional[int] = Field(default=0, description="Number of synthetic users generated")
    items_generated: Optional[int] = Field(default=0, description="Number of synthetic items generated")
    interactions_generated: Optional[int] = Field(default=0, description="Number of synthetic interactions generated")


class ColdStartResponse(BaseModel):
    """Response schema for cold_start task - cold-start problem solutions"""
    task_type: str = Field(description="Type of task, should be 'cold_start'")
    explanation: str = Field(description="Explanation of how GANs/VAEs/Hybrids solve cold-start")
    strategies: List[str] = Field(description="List of recommended strategies")
    recommended_approach: str = Field(description="Recommended approach for the specific scenario")


class DiversityResponse(BaseModel):
    """Response schema for diversity task - diversity enhancement suggestions"""
    task_type: str = Field(description="Type of task, should be 'diversity'")
    techniques: List[str] = Field(description="List of diversity enhancement techniques")
    implementation_notes: str = Field(description="Implementation notes for the techniques")
    expected_outcome: str = Field(description="Expected outcome from applying diversity techniques")


# Map task types to their respective schemas
TASK_SCHEMAS = {
    "generate": GenerateResponse,
    "cold_start": ColdStartResponse,
    "diversity": DiversityResponse,
}


# ✅ Base Page
def base(request):
    return render(request, 'base.html')


# ✅ User Registration
def UserRegisterActions(request):
    if request.method == 'POST':
        form = UserRegistrationForm(request.POST)
        if form.is_valid():
            form.save()
            messages.success(request, 'Registration successful.') 
            return render(request, 'UserRegistration.html')
        else:
            messages.error(request, 'Email or Mobile Already Exists')
    else:
        form = UserRegistrationForm()
    return render(request, 'UserRegistration.html', {'form': form})


# ✅ User Login
def UserLoginCheck(request):
    if request.method == "POST":
        loginid = request.POST.get('loginid')
        pswd = request.POST.get('password')
        try:
            user = UserRegistrationModel.objects.get(loginid=loginid, password=pswd)
            if user.status == "activated":
                request.session['id'] = user.id
                request.session['loggeduser'] = user.name
                return redirect('UserHome')
            else:
                messages.error(request, 'Your account is not activated.')
        except UserRegistrationModel.DoesNotExist:
            messages.error(request, 'Invalid Login ID or Password')
    return render(request, 'UserLogin.html')


# ✅ User Dashboard
def UserHome(request):
    return render(request, 'users/UserHome.html')


# ✅ Gemini Utility: Ask Gemini with a prompt and structured output
def call_gemini(prompt, task_type="generate"):
    try:
        schema = TASK_SCHEMAS.get(task_type, GenerateResponse)
        model = "gemini-2.5-flash"
        interaction = client.interactions.create(
            model=model,
            input=prompt,
            response_format={
                "type": "json",
                "mime_type": "application/json",
                "schema": schema.model_json_schema(),
            },
        )
        # Parse the structured JSON output
        response_data = schema.model_validate_json(interaction.output_text)
        return response_data
    except Exception as e:
        return {"task_type": task_type, "error": f"❌ Gemini Error: {str(e)}"}


# ✅ Generative AI Recommender View (based on GANs, VAEs, Hybrid)
def genai_recommender_view(request):
    output = ""
    task = ""
    
    if request.method == 'POST':
        task = request.POST.get("task_type")
        input_text = request.POST.get("input_text", "").strip()

        # Select prompt based on task
        if task == "generate":
            prompt = f"""
Act as a Generative AI system for recommendation. Generate synthetic user-item interaction data using GANs or VAEs.
Context:\n{input_text}
            """
        elif task == "cold_start":
            prompt = f"""
Explain how Generative AI (GANs/VAEs/Hybrids) can solve the cold-start problem in recommender systems.
Scenario:\n{input_text}
            """
        elif task == "diversity":
            prompt = f"""
Suggest how to enhance recommendation diversity using Generative AI (like VAEs or GANs).
Context:\n{input_text}
            """
        elif task == "evaluate":
            prompt = f"""
Analyze the following recommender system design and provide suggestions to improve it using Generative AI (e.g., GANs, VAEs, Transformer models):
\n{input_text}
            """
        else:
            prompt = "Invalid task."

        output = call_gemini(prompt, task_type=task)

    return render(request, 'users/genai_recommender.html', {
        "output": output,
        "task": task
    })


# ✅ Export Gemini Output to PDF
def export_pdf(request):
    if request.method == 'POST':
        pdf_content = request.POST.get("pdf_content", "")
        
        # Convert structured output to string for PDF export
        if pdf_content.startswith('{') and pdf_content.endswith('}'):
            import json
            try:
                data = json.loads(pdf_content)
                # Format structured data based on task type
                task_type = data.get('task_type', '')
                if task_type == 'generate':
                    pdf_content = f"""SYNTHETIC RECOMMENDATION DATA
                    
Task: {task_type}
Users Generated: {data.get('users_generated', 0)}
Items Generated: {data.get('items_generated', 0)}
Interactions Generated: {data.get('interactions_generated', 0)}

{synthetic_data}

---
Generated using Gemini 2.5 Flash"""
                elif task_type == 'cold_start':
                    pdf_content = f"""COLD-START PROBLEM SOLUTION

Task: {task_type}

{explanation}

Recommended Strategies:
{% for strategy in strategies %}
- {strategy}
{% endfor %}

Recommended Approach: {recommended_approach}

---
Generated using Gemini 2.5 Flash"""
                elif task_type == 'diversity':
                    pdf_content = f"""DIVERSITY ENHANCEMENT TECHNIQUES

Task: {task_type}

Techniques:
{% for technique in techniques %}
- {technique}
{% endfor %}

Implementation Notes: {implementation_notes}

Expected Outcome: {expected_outcome}

---
Generated using Gemini 2.5 Flash"""
                else:
                    pdf_content = json.dumps(data, indent=2)
            except json.JSONDecodeError:
                pdf_content = pdf_content
        else:
            pdf_content = pdf_content
        
        template = get_template("users/pdf.html")
        html_content = template.render({'content': pdf_content})
        response = HttpResponse(content_type='application/pdf')
        response['Content-Disposition'] = 'attachment; filename="genai_output.pdf"'
        pisa_status = pisa.CreatePDF(html_content, dest=response)
        if pisa_status.err:
            return HttpResponse('Error generating PDF', status=500)
        return response
