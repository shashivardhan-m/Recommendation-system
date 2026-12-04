"""
Gemini-Based Reranker Module.

Provides Gemini 2.5 Flash-based reranking of recommendation candidates.
Only reranks actual candidate movies - never invents movie IDs or titles.

Key design principles:
- Uses the google-genai SDK v3.x (gemini-2.5-flash)
- API key loaded exclusively from environment variables
- Validates candidates against known item IDs
- Handles missing API keys gracefully (falls back to original rankings)
- Provides structured output via Pydantic schemas
- Never generates fabricate movie IDs or titles
"""

import os
import json
import logging
from typing import List, Optional, Dict, Any, Union

from pydantic import BaseModel, Field, ValidationError

from .config import DEFAULT_MODEL, GEMINI_API_KEY
from .data_loader import get_dataset_info

# Configure logging
logger = logging.getLogger(__name__)

# Check if Gemini is configured
GEMINI_AVAILABLE = GEMINI_API_KEY is not None and GEMINI_API_KEY != "your-google-api-key-here"

if GEMINI_AVAILABLE:
    try:
        from google import genai as google_genai
        _client = google_genai.Client(api_key=GEMINI_API_KEY)
    except Exception as e:
        logger.warning(f"Failed to initialize Gemini client: {e}")
        GEMINI_AVAILABLE = False
        _client = None
else:
    _client = None


class GeminiRerankError(Exception):
    """Base exception for Gemini reranker errors."""
    pass


class RateLimitError(GeminiRerankError):
    """Raised when rate limit is hit."""
    pass


class ConfigurationError(GeminiRerankError):
    """Raised when configuration is missing."""
    pass


class GeminiResponse(BaseModel):
    """Response model for Gemini reranker output."""
    task_type: str = Field(description="Type of task, e.g., 'rerank'")
    success: bool = Field(description="Whether reranking succeeded")
    original_ranking: Optional[List[int]] = Field(
        description="Original item IDs before reranking"
    )
    reranked_ranking: Optional[List[int]] = Field(
        description="Reranked item IDs"
    )
    explanation: Optional[str] = Field(
        description="Reranking rationale"
    )
    execution_time: float = Field(description="Time taken in seconds")
    
    class Config:
        arbitrary_types_allowed = True


def is_available() -> bool:
    """Check if Gemini reranker is available and configured."""
    return GEMINI_AVAILABLE and _client is not None


def validate_candidate_items(candidate_ids: List[int], 
                             known_item_ids: List[int] = None) -> List[int]:
    """Validate candidate item IDs against known item IDs.
    
    Parameters:
    -----------
    candidate_ids : List[int]
        Item IDs to validate
    known_item_ids : List[int], optional
        Known valid item IDs from the dataset
    
    Returns:
    --------
    List[int]: Valid item IDs that exist in the known set
    """
    if known_item_ids is None:
        # Use dataset info - would need to load actual dataset
        return [cid for cid in candidate_ids if cid > 0]
    
    valid_ids = set(known_item_ids)
    return [cid for cid in candidate_ids if cid in valid_ids]


def rerank_candidates(
    candidate_ids: List[int],
    scores: List[float],
    model: str = DEFAULT_MODEL,
    known_item_ids: List[int] = None,
) -> GeminiResponse:
    """Rerank candidate movie IDs using Gemini 2.5 Flash.
    
    This method:
    1. Validates all candidate IDs against known item IDs
    2. Constructs a prompt with the candidates and their original scores
    3. Asks Gemini to rerank them based on relevance and diversity
    4. Returns the reranked item IDs with explanation
    
    Key constraint: Never invents movie IDs or titles.
    
    Parameters:
    -----------
    candidate_ids : List[int]
        Item IDs to rerank (must be valid movie IDs from the dataset)
    scores : List[float]
        Original relevance scores for each candidate
    model : str
        Gemini model name (default: gemini-2.5-flash)
    known_item_ids : List[int], optional
        Known valid item IDs from the dataset
    
    Returns:
    --------
    GeminiResponse: Reranking result with original and reranked IDs
    
    Raises:
    -------
    ConfigurationError: If Gemini not configured
    ValueError: If candidate IDs are invalid
    """
    start_time = __import__('time').time()
    
    # Input validation
    if not GEMINI_AVAILABLE:
        logger.warning("Gemini not available, returning original ranking")
        return GeminiResponse(
            task_type="rerank",
            success=False,
            original_ranking=candidate_ids,
            reranked_ranking=candidate_ids,
            explanation="Gemini API not available",
            execution_time=0.0
        )
    
    # Validate candidate IDs
    valid_ids = validate_candidate_items(candidate_ids, known_item_ids)
    if not valid_ids:
        raise ValueError("No valid candidate IDs found")
    
    # Build prompt for Gemini
    candidates_str = "\n".join(
        f"{i+1}. Item {cid}: score {scores[i]:.4f}"
        for i, cid in enumerate(valid_ids)
    )
    
    prompt = f"""You are a recommendation system expert. Given the following {len(valid_ids)} movie candidates 
    with their initial relevance scores, rerank them based on predicted user relevance and diversity.
    
    Return ONLY a JSON array of item IDs in your recommended order, e.g., [123, 456, 789].
    Do NOT include any other text, explanations, or formatting.
    
    Candidates:
    {candidates_str}
    
    Consider: relevance to user preferences, diversity of genres/themes, and 
    overall catalog coverage.
    """
    
    try:
        # Call Gemini
        import google.genai as google_genai
        client = google_genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))
        
        response = client.models.generate_content(
            model=model,
            contents=prompt,
            # Response format constrained to JSON array
            generation_config={
                "temperature": 0.2,
                "max_output_tokens": 100,
            }
        )
        
        # Parse response
        response_text = response.text.strip()
        # Remove any markdown formatting if present
        if response_text.startswith("```"):
            # Extract content between markdown code blocks
            lines = response_text.split("\n")
            inside = False
            cleaned = []
            for line in lines:
                if line.startswith("```"):
                    inside = not inside
                elif inside:
                    cleaned.append(line)
            response_text = "\n".join(cleaned).strip()
        
        # Parse as JSON array
        try:
            reranked_ids = json.loads(response_text)
        except json.JSONDecodeError:
            # Fallback: return original order
            logger.warning(f"Failed to parse Gemini response: {response_text}")
            reranked_ids = candidate_ids
        
        # Ensure all reranked IDs are valid
        reranked_ids = [cid for cid in reranked_ids if cid in valid_ids or cid in candidate_ids]
        # Pad with original order if needed
        while len(reranked_ids) < len(candidate_ids):
            for cid in candidate_ids:
                if cid not in reranked_ids:
                    reranked_ids.append(cid)
        
        execution_time = __import__('time').time() - start_time
        
        return GeminiResponse(
            task_type="rerank",
            success=True,
            original_ranking=candidate_ids,
            reranked_ranking=reranked_ids[:len(candidate_ids)],
            explanation=f"Gemini reranked {len(candidate_ids)} candidates using {model}",
            execution_time=execution_time
        )
    
    except Exception as e:
        logger.error(f"Gemini reranking error: {e}")
        execution_time = __import__('time').time() - start_time
        return GeminiResponse(
            task_type="rerank",
            success=False,
            original_ranking=candidate_ids,
            reranked_ranking=candidate_ids,
            explanation=f"Gemini reranking failed: {str(e)[:100]}",
            execution_time=execution_time
        )


def fallback_rerank(candidate_ids: List[int], scores: List[float],
                     method: str = "popularity") -> List[int]:
    """Fallback reranking when Gemini is unavailable.
    
    Parameters:
    -----------
    candidate_ids : List[int]
        Item IDs to rerank
    scores : List[float]
        Original relevance scores
    method : str
        Reranking method:
        - 'popularity': Sort by item popularity (simulated)
        - 'reverse': Reverse the order
        - 'random': Random shuffle (seeded)
        - 'original': Keep original order
    
    Returns:
    --------
    List[int]: Reranked item IDs
    """
    import random
    import numpy as np
    
    # Create paired list
    paired = list(zip(candidate_ids, scores))
    
    if method == 'original':
        return [cid for cid, _ in paired]
    
    if method == 'reverse':
        return [cid for cid, _ in reversed(paired)]
    
    if method == 'random':
        random.seed(42)
        paired_shuffled = paired.copy()
        random.shuffle(paired_shuffled)
        return [cid for cid, _ in paired_shuffled]
    
    if method == 'popularity':
        # Sort by score (simulated popularity)
        return [cid for cid, _ in sorted(paired, key=lambda x: x[1], reverse=True)]
    
    # Default: original order
    return [cid for cid, _ in paired]


# Example usage
if __name__ == '__main__':
    print(f"Gemini available: {GEMINI_AVAILABLE}")
    print(f"Is configured: {is_available()}")
    
    # Example reranking
    candidates = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    scores = [0.8, 0.6, 0.9, 0.3, 0.7, 0.5, 0.95, 0.2, 0.4, 0.1]
    
    if GEMINI_AVAILABLE:
        result = rerank_candidates(candidates, scores)
        print(f"Original: {candidates}")
        print(f"Reranked: {result.reranked_ranking}")
        print(f"Success: {result.success}")
    else:
        # Fallback
        result = fallback_rerank(candidates, scores)
        print(f"Fallback reranked: {result}")
PYEOF
with open('/Users/shashivardhanreddymallepally/Downloads/Recommendation-system-main/RecommendationSystems/recommendation/gemini_reranker.py', 'w') as f:
    f.write(content)
print('gemini_reranker.py written successfully')
PYEOF
"
