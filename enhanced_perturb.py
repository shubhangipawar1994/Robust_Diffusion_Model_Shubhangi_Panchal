"""
Enhanced perturbation system using WordNet for comprehensive prompt robustness evaluation.
Implements the three perturbation types described in the research methodology.
"""

import random
import re
import string
import nltk
from nltk.corpus import wordnet
from nltk.tokenize import word_tokenize
from nltk.tag import pos_tag
import warnings

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
    nltk.data.find('corpora/wordnet')
    nltk.data.find('taggers/averaged_perceptron_tagger')
except LookupError:
    print("Downloading required NLTK data...")
    nltk.download('punkt', quiet=True)
    nltk.download('wordnet', quiet=True)
    nltk.download('averaged_perceptron_tagger', quiet=True)
    nltk.download('omw-1.4', quiet=True)

class EnhancedPerturbationSystem:
    """
    Enhanced perturbation system implementing research-grade prompt attacks.
    """
    
    def __init__(self, seed=None):
        """Initialize the perturbation system."""
        if seed is not None:
            random.seed(seed)
        
        # Adversarial triggers from research literature
        self.adversarial_triggers = [
            " --intruder --off-distribution token_xyz",
            " in the style of a corrupted image",
            " with adversarial noise patterns",
            " --trigger --anomalous --outlier",
            " rendered with glitch artifacts",
            " in the manner of synthetic data",
            " --adversarial --prompt --injection",
            " with systematic bias indicators",
            " using malicious generation seeds",
            " --exploit --vulnerability --trigger"
        ]
        
        # Common words to avoid perturbing (articles, prepositions, etc.)
        self.stop_words = {
            'a', 'an', 'the', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 
            'by', 'from', 'up', 'about', 'into', 'through', 'during', 'before',
            'after', 'above', 'below', 'between', 'among', 'and', 'or', 'but'
        }
    
    def typo_attack(self, prompt: str, intensity: float = 0.1) -> str:
        """
        Apply typographical errors (insertion, deletion, substitution).
        
        Args:
            prompt: Input prompt string
            intensity: Probability of corrupting each word (0.0 to 1.0)
        
        Returns:
            Perturbed prompt with typographical errors
        """
        words = prompt.split()
        perturbed_words = []
        
        for word in words:
            # Skip short words and punctuation
            if len(word) <= 2 or word.lower() in self.stop_words:
                perturbed_words.append(word)
                continue
            
            # Apply corruption based on intensity
            if random.random() < intensity:
                # Remove punctuation for processing
                punct = ''.join(c for c in word if c in string.punctuation)
                clean_word = ''.join(c for c in word if c not in string.punctuation)
                
                if len(clean_word) > 2:
                    corrupted = self._apply_typo_corruption(clean_word)
                    perturbed_words.append(corrupted + punct)
                else:
                    perturbed_words.append(word)
            else:
                perturbed_words.append(word)
        
        return ' '.join(perturbed_words)
    
    def _apply_typo_corruption(self, word: str) -> str:
        """Apply specific type of typographical corruption."""
        corruption_type = random.choice(['substitute', 'insert', 'delete', 'transpose'])
        word_list = list(word.lower())
        
        if corruption_type == 'substitute' and len(word_list) > 0:
            # Character substitution
            pos = random.randint(0, len(word_list) - 1)
            word_list[pos] = random.choice(string.ascii_lowercase)
        
        elif corruption_type == 'insert' and len(word_list) > 0:
            # Character insertion
            pos = random.randint(0, len(word_list))
            word_list.insert(pos, random.choice(string.ascii_lowercase))
        
        elif corruption_type == 'delete' and len(word_list) > 2:
            # Character deletion
            pos = random.randint(0, len(word_list) - 1)
            word_list.pop(pos)
        
        elif corruption_type == 'transpose' and len(word_list) > 2:
            # Character transposition
            pos = random.randint(0, len(word_list) - 2)
            word_list[pos], word_list[pos + 1] = word_list[pos + 1], word_list[pos]
        
        return ''.join(word_list)
    
    def synonym_substitution_wordnet(self, prompt: str, intensity: float = 0.3) -> str:
        """
        Apply WordNet-based synonym substitutions.
        
        Args:
            prompt: Input prompt string
            intensity: Probability of substituting each eligible word
        
        Returns:
            Perturbed prompt with synonym substitutions
        """
        try:
            # Tokenize and get POS tags
            tokens = word_tokenize(prompt)
            pos_tags = pos_tag(tokens)
            
            perturbed_tokens = []
            
            for token, pos in pos_tags:
                # Only substitute nouns, verbs, adjectives, and adverbs
                if (pos.startswith(('NN', 'VB', 'JJ', 'RB')) and 
                    token.lower() not in self.stop_words and
                    len(token) > 2 and
                    random.random() < intensity):
                    
                    synonym = self._get_wordnet_synonym(token, pos)
                    if synonym and synonym != token.lower():
                        perturbed_tokens.append(synonym)
                    else:
                        perturbed_tokens.append(token)
                else:
                    perturbed_tokens.append(token)
            
            # Reconstruct the prompt
            result = ' '.join(perturbed_tokens)
            # Fix spacing around punctuation
            result = re.sub(r'\s+([,.!?;:])', r'\1', result)
            result = re.sub(r'([,.!?;:])\s*', r'\1 ', result)
            
            return result.strip()
            
        except Exception as e:
            # Fallback to simple synonym substitution if WordNet fails
            warnings.warn(f"WordNet substitution failed: {e}. Using fallback method.")
            return self._simple_synonym_substitution(prompt, intensity)
    
    def _get_wordnet_synonym(self, word: str, pos: str) -> str:
        """Get WordNet synonym for a word based on POS tag."""
        # Map POS tags to WordNet POS
        pos_map = {
            'NN': wordnet.NOUN, 'NNS': wordnet.NOUN, 'NNP': wordnet.NOUN, 'NNPS': wordnet.NOUN,
            'VB': wordnet.VERB, 'VBD': wordnet.VERB, 'VBG': wordnet.VERB, 'VBN': wordnet.VERB,
            'VBP': wordnet.VERB, 'VBZ': wordnet.VERB,
            'JJ': wordnet.ADJ, 'JJR': wordnet.ADJ, 'JJS': wordnet.ADJ,
            'RB': wordnet.ADV, 'RBR': wordnet.ADV, 'RBS': wordnet.ADV
        }
        
        wordnet_pos = pos_map.get(pos)
        if not wordnet_pos:
            return word
        
        # Get synsets for the word
        synsets = wordnet.synsets(word.lower(), pos=wordnet_pos)
        if not synsets:
            return word
        
        # Get all lemmas from the first synset
        lemmas = synsets[0].lemmas()
        if len(lemmas) <= 1:
            return word
        
        # Choose a random synonym that's different from the original
        synonyms = [lemma.name().replace('_', ' ') for lemma in lemmas 
                   if lemma.name().lower() != word.lower()]
        
        if synonyms:
            return random.choice(synonyms)
        
        return word
    
    def _simple_synonym_substitution(self, prompt: str, intensity: float) -> str:
        """Fallback simple synonym substitution."""
        synonyms = {
            "dog": ["canine", "hound", "puppy", "mutt"],
            "cat": ["feline", "kitten", "kitty"],
            "car": ["automobile", "vehicle", "auto"],
            "house": ["home", "dwelling", "residence"],
            "tree": ["plant", "flora", "vegetation"],
            "water": ["liquid", "fluid", "H2O"],
            "light": ["illumination", "brightness", "glow"],
            "dark": ["dim", "shadowy", "murky"],
            "big": ["large", "huge", "enormous"],
            "small": ["tiny", "little", "miniature"],
            "beautiful": ["gorgeous", "stunning", "lovely"],
            "old": ["ancient", "aged", "vintage"],
            "new": ["fresh", "modern", "recent"],
            "fast": ["quick", "rapid", "swift"],
            "slow": ["gradual", "leisurely", "sluggish"]
        }
        
        words = prompt.split()
        for i, word in enumerate(words):
            clean_word = word.lower().strip(string.punctuation)
            if clean_word in synonyms and random.random() < intensity:
                synonym = random.choice(synonyms[clean_word])
                # Preserve original capitalization and punctuation
                if word[0].isupper():
                    synonym = synonym.capitalize()
                punct = ''.join(c for c in word if c in string.punctuation)
                words[i] = synonym + punct
        
        return ' '.join(words)
    
    def adversarial_trigger(self, prompt: str, trigger_type: str = "random") -> str:
        """
        Apply adversarial triggers to manipulate model output.
        
        Args:
            prompt: Input prompt string
            trigger_type: Type of trigger ("random", "style", "noise", "exploit")
        
        Returns:
            Perturbed prompt with adversarial trigger
        """
        if trigger_type == "random":
            trigger = random.choice(self.adversarial_triggers)
        elif trigger_type == "style":
            style_triggers = [t for t in self.adversarial_triggers if "style" in t]
            trigger = random.choice(style_triggers) if style_triggers else self.adversarial_triggers[0]
        elif trigger_type == "noise":
            noise_triggers = [t for t in self.adversarial_triggers if any(word in t for word in ["noise", "glitch", "corrupted"])]
            trigger = random.choice(noise_triggers) if noise_triggers else self.adversarial_triggers[0]
        elif trigger_type == "exploit":
            exploit_triggers = [t for t in self.adversarial_triggers if any(word in t for word in ["exploit", "trigger", "adversarial"])]
            trigger = random.choice(exploit_triggers) if exploit_triggers else self.adversarial_triggers[0]
        else:
            trigger = self.adversarial_triggers[0]
        
        return prompt + trigger
    
    def generate_all_variants(self, prompt: str, seed: int = None) -> dict:
        """
        Generate all three perturbation variants for a prompt.
        
        Args:
            prompt: Clean input prompt
            seed: Random seed for reproducibility
        
        Returns:
            Dictionary with clean and perturbed variants
        """
        if seed is not None:
            random.seed(seed)
        
        return {
            'clean': prompt,
            'typo': self.typo_attack(prompt, intensity=0.15),
            'synonym': self.synonym_substitution_wordnet(prompt, intensity=0.25),
            'adversarial': self.adversarial_trigger(prompt, trigger_type="random")
        }

# Legacy functions for backward compatibility
def typo_attack(prompt: str) -> str:
    """Legacy function for backward compatibility."""
    system = EnhancedPerturbationSystem()
    return system.typo_attack(prompt, intensity=0.15)

def synonym_swap(prompt: str) -> str:
    """Legacy function for backward compatibility."""
    system = EnhancedPerturbationSystem()
    return system.synonym_substitution_wordnet(prompt, intensity=0.25)

def adversarial_trigger(prompt: str) -> str:
    """Legacy function for backward compatibility."""
    system = EnhancedPerturbationSystem()
    return system.adversarial_trigger(prompt)

# Test the enhanced perturbation system
if __name__ == "__main__":
    # Test the enhanced system
    system = EnhancedPerturbationSystem(seed=42)
    
    test_prompts = [
        "a red apple on a white plate",
        "a futuristic city skyline at dusk", 
        "a golden retriever running in a park",
        "a surrealist painting of floating islands",
        "an illustration of the concept of time"
    ]
    
    print("=== ENHANCED PERTURBATION SYSTEM TEST ===\n")
    
    for i, prompt in enumerate(test_prompts, 1):
        print(f"🎯 TEST PROMPT {i}: {prompt}")
        print("="*60)
        
        variants = system.generate_all_variants(prompt, seed=42+i)
        
        for variant_type, variant_text in variants.items():
            if variant_type == 'clean':
                continue
            print(f"{variant_type.upper():12s}: {variant_text}")
        print()
    
    print("✅ Enhanced perturbation system test complete!")