"""
Preprocessing Module
Handles text preprocessing for code snippets
"""

import re
import pandas as pd
from typing import List
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class CodePreprocessor:
    """
    Preprocesses code snippets for machine learning models
    """
    
    def __init__(self, 
                 remove_comments: bool = True,
                 remove_extra_whitespace: bool = True,
                 lowercase: bool = False):
        """
        Initialize preprocessor
        
        Args:
            remove_comments: Whether to remove code comments
            remove_extra_whitespace: Whether to normalize whitespace
            lowercase: Whether to convert to lowercase (not recommended for code)
        """
        self.remove_comments = remove_comments
        self.remove_extra_whitespace = remove_extra_whitespace
        self.lowercase = lowercase
    
    def _remove_c_style_comments(self, code: str) -> str:
        """Remove C/C++/Java style comments"""
        # Remove single-line comments
        code = re.sub(r'//.*?$', '', code, flags=re.MULTILINE)
        # Remove multi-line comments
        code = re.sub(r'/\*.*?\*/', '', code, flags=re.DOTALL)
        return code
    
    def _remove_python_comments(self, code: str) -> str:
        """Remove Python style comments"""
        # Remove single-line comments
        code = re.sub(r'#.*?$', '', code, flags=re.MULTILINE)
        # Remove docstrings
        code = re.sub(r'""".*?"""', '', code, flags=re.DOTALL)
        code = re.sub(r"'''.*?'''", '', code, flags=re.DOTALL)
        return code
    
    def _remove_comments_generic(self, code: str) -> str:
        """Remove comments (generic approach)"""
        code = self._remove_c_style_comments(code)
        code = self._remove_python_comments(code)
        return code
    
    def _normalize_whitespace(self, code: str) -> str:
        """Normalize excessive whitespace"""
        # Replace multiple spaces with single space
        code = re.sub(r' +', ' ', code)
        # Replace multiple newlines with single newline
        code = re.sub(r'\n+', '\n', code)
        # Remove trailing/leading whitespace
        code = code.strip()
        return code
    
    def preprocess_code(self, code: str) -> str:
        """
        Preprocess a single code snippet
        
        Args:
            code: Raw code string
            
        Returns:
            Preprocessed code string
        """
        if pd.isna(code):
            return ""
        
        code = str(code)
        
        # Remove comments if specified
        if self.remove_comments:
            code = self._remove_comments_generic(code)
        
        # Normalize whitespace
        if self.remove_extra_whitespace:
            code = self._normalize_whitespace(code)
        
        # Convert to lowercase (usually not recommended for code)
        if self.lowercase:
            code = code.lower()
        
        return code
    
    def preprocess_dataframe(self, df: pd.DataFrame, 
                            code_column: str = 'code') -> pd.DataFrame:
        """
        Preprocess code column in a DataFrame
        
        Args:
            df: Input DataFrame
            code_column: Name of column containing code
            
        Returns:
            DataFrame with preprocessed code
        """
        logger.info(f"Preprocessing {len(df)} code samples...")
        
        df = df.copy()
        df[code_column] = df[code_column].apply(self.preprocess_code)
        
        # Remove empty samples after preprocessing
        original_len = len(df)
        df = df[df[code_column].str.len() > 0].reset_index(drop=True)
        removed = original_len - len(df)
        
        if removed > 0:
            logger.warning(f"Removed {removed} empty samples after preprocessing")
        
        logger.info(f"Preprocessing complete. {len(df)} samples remaining.")
        
        return df
    
    def get_code_statistics(self, df: pd.DataFrame, 
                           code_column: str = 'code') -> dict:
        """
        Get statistics about code samples
        
        Args:
            df: DataFrame with code
            code_column: Name of code column
            
        Returns:
            Dictionary with statistics
        """
        code_lengths = df[code_column].str.len()
        
        stats = {
            'mean_length': code_lengths.mean(),
            'median_length': code_lengths.median(),
            'min_length': code_lengths.min(),
            'max_length': code_lengths.max(),
            'std_length': code_lengths.std()
        }
        
        logger.info("Code Statistics:")
        for key, value in stats.items():
            logger.info(f"  {key}: {value:.2f}")
        
        return stats


class MinimalPreprocessor:
    """
    Minimal preprocessing - just basic cleaning
    Useful for deep learning models that learn from raw code
    """
    
    def preprocess_code(self, code: str) -> str:
        """Minimal preprocessing"""
        if pd.isna(code):
            return ""
        
        code = str(code).strip()
        return code
    
    def preprocess_dataframe(self, df: pd.DataFrame, 
                            code_column: str = 'code') -> pd.DataFrame:
        """Preprocess DataFrame with minimal processing"""
        df = df.copy()
        df[code_column] = df[code_column].apply(self.preprocess_code)
        
        # Remove empty samples
        df = df[df[code_column].str.len() > 0].reset_index(drop=True)
        
        return df


# if __name__ == "__main__":
#     # Test preprocessing
#     sample_code = """
#     # This is a comment
#     def hello():
#         // Another comment
#         print("Hello World")  # inline comment
#         /* Multi-line
#            comment */
#         return None
#     """
    
#     # Test with comment removal
#     preprocessor = CodePreprocessor(remove_comments=True)
#     processed = preprocessor.preprocess_code(sample_code)
#     print("Processed code:")
#     print(processed)
    
#     # Test minimal preprocessing
#     min_preprocessor = MinimalPreprocessor()
#     minimal = min_preprocessor.preprocess_code(sample_code)
#     print("\nMinimal preprocessing:")
#     print(minimal)
