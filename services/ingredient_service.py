"""
Ingredient Service

Handles ingredient parsing, INCI canonicalization, and hazard tagging.
Processes raw ingredient text into structured format with standardized
names and safety classifications for analysis.
"""

import logging
import re
import csv
import os
from typing import List, Dict, Any, Set, Tuple
import pandas as pd
from .config import Config

logger = logging.getLogger(__name__)

class IngredientService:
    """
    Service for ingredient processing, canonicalization, and classification.
    Handles INCI name mapping, hazard tagging, and ingredient parsing.
    """
    
    def __init__(self):
        self.config = Config()
        self.alias_map = {}
        self.hazard_tags = {}
        self.inci_patterns = {}
        
        # Load ingredient data
        self._load_ingredient_data()
    
    def _load_ingredient_data(self):
        """Load ingredient alias map and hazard data."""
        try:
            data_folder = self.config.get('DATA_FOLDER', 'data')
            alias_file = os.path.join(data_folder, 'alias_map.csv')
            
            if os.path.exists(alias_file):
                df = pd.read_csv(alias_file)
                
                for _, row in df.iterrows():
                    common_name = str(row.get('common_name', '')).strip().lower()
                    inci_name = str(row.get('inci_name', '')).strip()
                    tags = str(row.get('tags', '')).strip()
                    
                    if common_name and inci_name:
                        self.alias_map[common_name] = {
                            'inci': inci_name,
                            'tags': [tag.strip() for tag in tags.split(',') if tag.strip()]
                        }
                
                logger.info(f"Loaded {len(self.alias_map)} ingredient mappings")
            else:
                logger.warning(f"Alias map file not found: {alias_file}")
                
        except Exception as e:
            logger.error(f"Failed to load ingredient data: {str(e)}")
    
    def parse_ingredients(self, text: str) -> List[str]:
        """
        Parse ingredient text into individual ingredient names.
        
        Args:
            text: Raw ingredient text (comma-separated, etc.)
        
        Returns:
            List of individual ingredient names
        """
        if not text or not text.strip():
            return []
        
        try:
            # Clean the text
            cleaned_text = self._clean_ingredient_text(text)
            
            # Split by common delimiters
            delimiters = [',', ';', '\n', '|', '•', '-', '–', '—']
            ingredients = [cleaned_text]
            
            for delimiter in delimiters:
                new_ingredients = []
                for ingredient in ingredients:
                    new_ingredients.extend(part.strip() for part in ingredient.split(delimiter))
                ingredients = [ing for ing in new_ingredients if ing]
            
            # Filter and clean ingredients
            parsed_ingredients = []
            for ingredient in ingredients:
                cleaned = self._clean_individual_ingredient(ingredient)
                if cleaned and len(cleaned) > 2:  # Filter very short strings
                    parsed_ingredients.append(cleaned)
            
            # Remove duplicates while preserving order
            seen = set()
            unique_ingredients = []
            for ingredient in parsed_ingredients:
                ingredient_lower = ingredient.lower()
                if ingredient_lower not in seen:
                    seen.add(ingredient_lower)
                    unique_ingredients.append(ingredient)
            
            logger.debug(f"Parsed {len(unique_ingredients)} ingredients from text")
            return unique_ingredients
            
        except Exception as e:
            logger.error(f"Ingredient parsing error: {str(e)}")
            return []
    
    def _clean_ingredient_text(self, text: str) -> str:
        """Clean raw ingredient text."""
        # Remove common prefixes/suffixes
        text = re.sub(r'^(ingredients?:?|contains?:?)', '', text, flags=re.IGNORECASE)
        text = re.sub(r'\(.*?\)', '', text)  # Remove parenthetical content
        text = re.sub(r'\[.*?\]', '', text)  # Remove bracketed content
        text = re.sub(r'\s+', ' ', text)     # Normalize whitespace
        
        return text.strip()
    
    def _clean_individual_ingredient(self, ingredient: str) -> str:
        """Clean individual ingredient name."""
        # Remove common non-ingredient words
        stopwords = {
            'and', 'or', 'with', 'from', 'derived', 'extract', 'oil', 'water',
            'natural', 'organic', 'pure', 'grade', 'pharmaceutical', 'cosmetic'
        }
        
        # Clean up the ingredient
        ingredient = ingredient.strip()
        ingredient = re.sub(r'^\d+[\.\)]\s*', '', ingredient)  # Remove numbering
        ingredient = re.sub(r'^[•\-\*]\s*', '', ingredient)    # Remove bullet points
        ingredient = re.sub(r'\s+', ' ', ingredient)           # Normalize spaces
        
        # Don't filter out if it's likely an INCI name (contains specific patterns)
        if self._looks_like_inci(ingredient):
            return ingredient
        
        # Filter out if it's just stopwords
        words = ingredient.lower().split()
        if all(word in stopwords for word in words):
            return ""
        
        return ingredient
    
    def _looks_like_inci(self, ingredient: str) -> bool:
        """Check if text looks like an INCI name."""
        # INCI patterns: often contain specific suffixes or are all caps
        inci_indicators = [
            r'.*acid$',           # Acids
            r'.*ate$',            # Esters
            r'.*yl\s',            # Alkyl groups
            r'.*oxide$',          # Oxides
            r'.*sulfate$',        # Sulfates
            r'^[A-Z][A-Z\s]+$',   # All caps format
            r'.*glycol$',         # Glycols
            r'.*amine$',          # Amines
        ]
        
        return any(re.match(pattern, ingredient, re.IGNORECASE) for pattern in inci_indicators)
    
    def canonicalize_ingredients(self, ingredients: List[str]) -> List[Dict[str, Any]]:
        """
        Convert ingredient names to canonical INCI format with tags.
        
        Args:
            ingredients: List of ingredient names
        
        Returns:
            List of dictionaries with canonical information
        """
        canonicalized = []
        
        for original in ingredients:
            canonical_info = self._canonicalize_single_ingredient(original)
            canonicalized.append(canonical_info)
        
        return canonicalized
    
    def _canonicalize_single_ingredient(self, ingredient: str) -> Dict[str, Any]:
        """Canonicalize a single ingredient."""
        original = ingredient.strip()
        original_lower = original.lower()
        
        # Direct lookup in alias map
        if original_lower in self.alias_map:
            mapping = self.alias_map[original_lower]
            return {
                'original': original,
                'canonical': mapping['inci'],
                'inci': mapping['inci'],
                'tags': mapping['tags'],
                'confidence': 1.0
            }
        
        # Partial matching for common variations
        canonical_match = self._find_partial_match(original_lower)
        if canonical_match:
            return {
                'original': original,
                'canonical': canonical_match['inci'],
                'inci': canonical_match['inci'],
                'tags': canonical_match['tags'],
                'confidence': canonical_match['confidence']
            }
        
        # Attempt to infer INCI format
        inferred_inci = self._infer_inci_name(original)
        inferred_tags = self._infer_tags(original)
        
        return {
            'original': original,
            'canonical': inferred_inci,
            'inci': inferred_inci,
            'tags': inferred_tags,
            'confidence': 0.3  # Low confidence for inferred
        }
    
    def _find_partial_match(self, ingredient: str) -> Dict[str, Any]:
        """Find partial matches in the alias map."""
        best_match = None
        best_score = 0.0
        
        for alias, mapping in self.alias_map.items():
            # Calculate similarity score
            score = self._calculate_similarity(ingredient, alias)
            
            if score > best_score and score > 0.7:  # Threshold for partial matching
                best_score = score
                best_match = {
                    'inci': mapping['inci'],
                    'tags': mapping['tags'],
                    'confidence': score
                }
        
        return best_match
    
    def _calculate_similarity(self, str1: str, str2: str) -> float:
        """Calculate string similarity using simple token overlap."""
        tokens1 = set(str1.lower().split())
        tokens2 = set(str2.lower().split())
        
        if not tokens1 or not tokens2:
            return 0.0
        
        intersection = tokens1.intersection(tokens2)
        union = tokens1.union(tokens2)
        
        return len(intersection) / len(union) if union else 0.0
    
    def _infer_inci_name(self, ingredient: str) -> str:
        """Attempt to infer INCI name from common name."""
        # Basic transformations for common cases
        ingredient = ingredient.strip()
        
        # If it already looks like INCI, return as-is
        if self._looks_like_inci(ingredient):
            return ingredient
        
        # Common transformations
        transformations = [
            (r'\bvitamin\s+e\b', 'Tocopherol', re.IGNORECASE),
            (r'\bvitamin\s+c\b', 'Ascorbic Acid', re.IGNORECASE),
            (r'\bvitamin\s+a\b', 'Retinol', re.IGNORECASE),
            (r'\bhyaluronic\s+acid\b', 'Sodium Hyaluronate', re.IGNORECASE),
            (r'\bshea\s+butter\b', 'Butyrospermum Parkii', re.IGNORECASE),
            (r'\bcoconut\s+oil\b', 'Cocos Nucifera Oil', re.IGNORECASE),
            (r'\bjojoba\s+oil\b', 'Simmondsia Chinensis Oil', re.IGNORECASE),
        ]
        
        for pattern, replacement, flags in transformations:
            if re.search(pattern, ingredient, flags):
                return re.sub(pattern, replacement, ingredient, flags=flags)
        
        # Title case as fallback
        return ingredient.title()
    
    def _infer_tags(self, ingredient: str) -> List[str]:
        """Infer safety/functional tags for an ingredient."""
        ingredient_lower = ingredient.lower()
        tags = []
        
        # Safety-related tags
        if any(term in ingredient_lower for term in ['acid', 'peel', 'exfoliant']):
            tags.append('exfoliant')
        
        if any(term in ingredient_lower for term in ['fragrance', 'parfum', 'essential oil']):
            tags.append('fragrance')
            tags.append('potential_allergen')
        
        if any(term in ingredient_lower for term in ['alcohol', 'denat']):
            tags.append('drying')
        
        if any(term in ingredient_lower for term in ['sulfate', 'sls', 'sles']):
            tags.append('surfactant')
            tags.append('potential_irritant')
        
        if any(term in ingredient_lower for term in ['retinol', 'tretinoin', 'retin']):
            tags.append('anti_aging')
            tags.append('photosensitizing')
        
        if any(term in ingredient_lower for term in ['salicylic', 'glycolic', 'lactic']):
            tags.append('exfoliant')
            tags.append('photosensitizing')
        
        # Functional tags
        if any(term in ingredient_lower for term in ['oil', 'butter', 'wax']):
            tags.append('emollient')
        
        if any(term in ingredient_lower for term in ['gel', 'glycerin', 'hyaluronic']):
            tags.append('humectant')
        
        if any(term in ingredient_lower for term in ['zinc', 'titanium']):
            tags.append('sunscreen')
        
        return list(set(tags))  # Remove duplicates
    
    def get_hazard_level(self, ingredient: str) -> str:
        """
        Get hazard level for an ingredient.
        
        Args:
            ingredient: Ingredient name
        
        Returns:
            Hazard level string
        """
        canonicalized = self._canonicalize_single_ingredient(ingredient)
        tags = canonicalized.get('tags', [])
        
        # Determine hazard level based on tags
        if any(tag in ['toxic', 'banned', 'restricted'] for tag in tags):
            return 'HIGH'
        elif any(tag in ['potential_irritant', 'potential_allergen', 'photosensitizing'] for tag in tags):
            return 'MEDIUM'
        elif any(tag in ['fragrance', 'drying'] for tag in tags):
            return 'LOW'
        else:
            return 'MINIMAL'
    
    def get_ingredient_categories(self, ingredients: List[str]) -> Dict[str, List[str]]:
        """
        Categorize ingredients by function.
        
        Args:
            ingredients: List of ingredient names
        
        Returns:
            Dictionary mapping categories to ingredient lists
        """
        categories = {
            'emollients': [],
            'humectants': [],
            'surfactants': [],
            'preservatives': [],
            'active_ingredients': [],
            'fragrances': [],
            'colorants': [],
            'other': []
        }
        
        for ingredient in ingredients:
            canonicalized = self._canonicalize_single_ingredient(ingredient)
            tags = canonicalized.get('tags', [])
            categorized = False
            
            if 'emollient' in tags:
                categories['emollients'].append(ingredient)
                categorized = True
            if 'humectant' in tags:
                categories['humectants'].append(ingredient)
                categorized = True
            if 'surfactant' in tags:
                categories['surfactants'].append(ingredient)
                categorized = True
            if 'preservative' in tags:
                categories['preservatives'].append(ingredient)
                categorized = True
            if any(tag in ['anti_aging', 'exfoliant', 'sunscreen'] for tag in tags):
                categories['active_ingredients'].append(ingredient)
                categorized = True
            if 'fragrance' in tags:
                categories['fragrances'].append(ingredient)
                categorized = True
            if 'colorant' in tags:
                categories['colorants'].append(ingredient)
                categorized = True
            
            if not categorized:
                categories['other'].append(ingredient)
        
        return categories
