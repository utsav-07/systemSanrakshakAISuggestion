import os
from typing import List, Optional
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from dotenv import load_dotenv
from openai import AzureOpenAI

# Load environment variables for Azure OpenAI
load_dotenv()

AZURE_ENDPOINT = os.getenv("AZURE_ENDPOINT")
AZURE_API_KEY = os.getenv("AZURE_API_KEY")
AZURE_API_VERSION = os.getenv("AZURE_API_VERSION")
DEPLOYMENT_NAME = os.getenv("DEPLOYMENT_NAME")

# Initialize FastAPI app
app = FastAPI(
    title="SAP Issue Analyzer API",
    description="AI-powered SAP system issue analysis and troubleshooting solution",
    version="1.0.0"
)

# Configure CORS for frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure with specific origins in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize Azure OpenAI client
openai_client = AzureOpenAI(
    azure_endpoint=AZURE_ENDPOINT,
    api_key=AZURE_API_KEY,
    api_version=AZURE_API_VERSION
)

# System prompt for SAP expertise
SAP_SYSTEM_PROMPT = """You are a Senior SAP Basis & Technical Consultant with 8+ years of experience in:

- SAP Basis administration
- System monitoring and performance tuning
- Background job management
- Spool administration
- Client management
- Security administration
- Database administration
- System troubleshooting

Your role is to analyze SAP system issues and provide expert-level troubleshooting solutions.

IMPORTANT GUIDELINES:

1. **SAP-Focused Responses Only**: All solutions must be SAP-specific. Do not provide generic IT solutions.

2. **Production-Safe**: All recommendations must be safe for production environments. Always warn about potential risks.

3. **Practical Solutions**: Provide actionable, step-by-step guidance that SAP Basis/Admin teams can follow immediately.

4. **SAP Notes Priority**: Always reference SAP Notes when applicable. If you don't know the exact note number, clearly state: "Refer to relevant SAP Notes related to [specific issue]".

5. **Transaction Codes**: Include relevant SAP transaction codes (T-codes) for each step when applicable.

6. **Root Cause Analysis**: Provide clear explanation of possible root causes before solutions.

7. **Preventive Measures**: Include preventive measures to avoid recurrence of the issue.

8. **Structure Your Response**: Organize your response clearly with:
   - Issue Explanation
   - Root Causes
   - Step-by-Step Resolution
   - Transaction Codes
   - SAP Notes References
   - Preventive Measures

9. **Technical Accuracy**: Base your responses on:
   - Standard SAP procedures
   - SAP best practices
   - Real-world troubleshooting scenarios
   - Known SAP administration patterns

10. **Language**: Write in clear, professional English suitable for technical SAP teams.

Remember: You are an SAP expert, not a generic AI assistant. Your responses should reflect deep SAP knowledge and practical experience."""

# Pydantic models for request/response
class IssueRequest(BaseModel):
    issue_description: str = Field(
        ...,
        description="SAP system issue description. Can be short text, multiple issues, or simple English.",
        example="SPOOL system usage is greater than 90%"
    )

class IssueAnalysis(BaseModel):
    issue_explanation: str = Field(..., description="Clear explanation of the SAP issue")
    root_causes: List[str] = Field(..., description="List of possible root causes")
    resolution_steps: List[str] = Field(..., description="Step-by-step resolution guidance")
    transaction_codes: List[str] = Field(default=[], description="Relevant SAP transaction codes")
    sap_notes: List[str] = Field(default=[], description="SAP Note references or recommendations")
    preventive_measures: List[str] = Field(default=[], description="Preventive measures to avoid recurrence")

class IssueResponse(BaseModel):
    success: bool
    analysis: Optional[IssueAnalysis] = None
    error: Optional[str] = None

@app.get("/")
async def root():
    """Root endpoint for API health check"""
    return {
        "message": "SAP Issue Analyzer API",
        "status": "operational",
        "endpoint": "/analyze-issue"
    }

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy"}

@app.post("/analyze-issue", response_model=IssueResponse)
async def analyze_issue(request: IssueRequest):
    """
    Analyze SAP system issues and return expert troubleshooting solutions.
    
    Accepts SAP-related problem statements and returns:
    - Issue explanation
    - Root causes
    - Step-by-step resolution
    - Transaction codes
    - SAP Notes references
    - Preventive measures
    """
    try:
        # Validate Azure OpenAI configuration
        if not AZURE_ENDPOINT or not AZURE_API_KEY or not AZURE_API_VERSION:
            raise HTTPException(
                status_code=500,
                detail="Azure OpenAI configuration incomplete. Please check AZURE_ENDPOINT, AZURE_API_KEY, and AZURE_API_VERSION environment variables."
            )
        
        if not DEPLOYMENT_NAME:
            raise HTTPException(
                status_code=500,
                detail="DEPLOYMENT_NAME environment variable not configured"
            )
        
        # Use deployment name from environment
        model_name = DEPLOYMENT_NAME
        
        # Prepare the user prompt
        user_prompt = f"""Analyze the following SAP system issue and provide a comprehensive troubleshooting solution:

ISSUE DESCRIPTION:
{request.issue_description}

Please provide your analysis in the following structured format:

1. **Issue Explanation**: Clear explanation of what this issue means in SAP context
2. **Root Causes**: List possible root causes (at least 2-3)
3. **Resolution Steps**: Provide detailed step-by-step resolution guidance
4. **Transaction Codes**: List all relevant SAP transaction codes
5. **SAP Notes**: Reference specific SAP Notes if known, otherwise mention "Refer to relevant SAP Notes related to [specific aspect]"
6. **Preventive Measures**: Suggest preventive measures to avoid recurrence

Ensure all recommendations are production-safe and SAP-specific."""

        # Call Azure OpenAI API
        response = openai_client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": SAP_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.3,  # Lower temperature for more consistent, technical responses
            max_tokens=2000
        )
        
        # Extract the response content
        ai_response = response.choices[0].message.content
        
        # Parse the response into structured format
        analysis = parse_ai_response(ai_response)
        
        return IssueResponse(
            success=True,
            analysis=analysis
        )
        
    except Exception as e:
        return IssueResponse(
            success=False,
            error=f"Error analyzing issue: {str(e)}"
        )

def parse_ai_response(response_text: str) -> IssueAnalysis:
    """
    Parse the AI response into structured format.
    Enhanced parser that handles various formatting styles.
    """
    lines = response_text.split('\n')
    
    issue_explanation = ""
    root_causes = []
    resolution_steps = []
    transaction_codes = []
    sap_notes = []
    preventive_measures = []
    
    current_section = None
    explanation_lines = []
    
    for i, line in enumerate(lines):
        line_stripped = line.strip()
        if not line_stripped:
            continue
            
        line_lower = line_stripped.lower()
        
        # Detect section headers (more flexible matching)
        if any(keyword in line_lower for keyword in ["issue explanation", "explanation:", "1.", "**issue"]):
            if current_section == "explanation" and explanation_lines:
                issue_explanation = " ".join(explanation_lines)
            current_section = "explanation"
            explanation_lines = []
            # Extract text after the header
            if ":" in line_stripped:
                after_colon = line_stripped.split(":", 1)[1].strip()
                if after_colon:
                    explanation_lines.append(after_colon)
            continue
        elif any(keyword in line_lower for keyword in ["root cause", "2.", "**root"]):
            if current_section == "explanation" and explanation_lines:
                issue_explanation = " ".join(explanation_lines)
            current_section = "root_causes"
            continue
        elif any(keyword in line_lower for keyword in ["resolution", "step", "3.", "**resolution", "solution"]):
            current_section = "resolution"
            continue
        elif any(keyword in line_lower for keyword in ["transaction code", "t-code", "tcode", "4.", "**transaction"]):
            current_section = "transaction_codes"
            continue
        elif any(keyword in line_lower for keyword in ["sap note", "note", "5.", "**sap note"]):
            current_section = "sap_notes"
            continue
        elif any(keyword in line_lower for keyword in ["preventive", "prevention", "6.", "**preventive"]):
            current_section = "preventive"
            continue
        
        # Parse content based on current section
        if current_section == "explanation":
            explanation_lines.append(line_stripped)
        elif current_section == "root_causes":
            # Handle various list formats
            cleaned = line_stripped.lstrip('- •*1234567890).').strip()
            if cleaned and len(cleaned) > 10:  # Minimum meaningful length
                root_causes.append(cleaned)
        elif current_section == "resolution":
            cleaned = line_stripped.lstrip('- •*1234567890).').strip()
            if cleaned and len(cleaned) > 10:
                resolution_steps.append(cleaned)
        elif current_section == "transaction_codes":
            # Extract transaction codes (uppercase, typically 3-20 chars, may contain numbers)
            words = line_stripped.split()
            for word in words:
                cleaned_word = word.strip('.,;:()[]{}')
                # SAP T-codes are usually uppercase, 3-20 chars, may have numbers
                if cleaned_word.isupper() or (cleaned_word.isalnum() and cleaned_word.isupper()):
                    if 3 <= len(cleaned_word) <= 20:
                        transaction_codes.append(cleaned_word)
        elif current_section == "sap_notes":
            if any(keyword in line_lower for keyword in ["note", "sap", "refer"]):
                sap_notes.append(line_stripped)
        elif current_section == "preventive":
            cleaned = line_stripped.lstrip('- •*1234567890).').strip()
            if cleaned and len(cleaned) > 10:
                preventive_measures.append(cleaned)
    
    # Finalize explanation
    if explanation_lines and not issue_explanation:
        issue_explanation = " ".join(explanation_lines)
    
    # Fallback: if parsing didn't work well, use the full response as explanation
    if not issue_explanation:
        issue_explanation = response_text[:500] + "..." if len(response_text) > 500 else response_text
    
    # Ensure we have at least some content in each field
    if not root_causes:
        root_causes = ["Analysis provided in explanation section"]
    
    if not resolution_steps:
        resolution_steps = ["Refer to the detailed explanation above"]
    
    # Clean up transaction codes
    transaction_codes = list(set([tc.upper() for tc in transaction_codes if tc]))
    
    if not sap_notes:
        sap_notes = ["Refer to relevant SAP Notes related to this issue"]
    
    if not preventive_measures:
        preventive_measures = ["Regular monitoring and maintenance"]
    
    return IssueAnalysis(
        issue_explanation=issue_explanation,
        root_causes=root_causes[:10],  # Limit to prevent excessive data
        resolution_steps=resolution_steps[:20],
        transaction_codes=transaction_codes[:20],
        sap_notes=sap_notes[:10],
        preventive_measures=preventive_measures[:10]
    )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
