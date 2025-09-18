#!/usr/bin/env python3
"""
Robust RFP Scoring System - Error-Resistant Version

This version handles LLM response errors gracefully and provides fallback mechanisms
for when JSON parsing fails.
"""

import os
import json
import logging
import re
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, asdict
from datetime import datetime
import pandas as pd

from document_processor import DocumentProcessor
from criteria_extractor import CriteriaExtractor
from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class SimpleScore:
    """Simple scoring result structure"""
    bidder_name: str
    criteria_id: str
    criteria_text: str
    awarded_marks: float
    max_marks: float
    scoring_method: str
    rationale: str
    confidence: float

class RobustScoringSystem:
    """Error-resistant RFP scoring system"""
    
    def __init__(self, model_name: str = "llama3.2:3b"):
        self.model_name = model_name
        self.llm = ChatOllama(model=model_name)
        self.document_processor = DocumentProcessor()
        self.criteria_extractor = CriteriaExtractor(model_name)
        
        # Simple scoring prompt
        self.simple_scoring_prompt = PromptTemplate.from_template("""
        Analyze the bidder information against the evaluation criteria and provide a score.
        
        Criteria: {criteria_text}
        Marking System: {marking_system}
        Maximum Marks: {max_marks}
        
        Bidder Information: {bidder_info}
        
        Based on this information, provide:
        1. Score (number between 0 and {max_marks})
        2. Brief justification (1-2 sentences)
        
        Score: [Your score here]
        Justification: [Your justification here]
        """)
    
    def extract_score_from_text(self, response: str, max_marks: str) -> tuple[float, str]:
        """Extract score and justification from text response"""
        try:
            max_marks_value = float(max_marks) if max_marks.isdigit() else 10.0
        except:
            max_marks_value = 10.0
        
        # Extract score
        score_patterns = [
            r'Score:\s*(\d+(?:\.\d+)?)',
            r'score[:\s]*(\d+(?:\.\d+)?)',
            r'marks?[:\s]*(\d+(?:\.\d+)?)',
            r'(\d+(?:\.\d+)?)\s*(?:marks?|points?)',
        ]
        
        awarded_marks = 0.0
        for pattern in score_patterns:
            match = re.search(pattern, response, re.IGNORECASE)
            if match:
                try:
                    awarded_marks = min(float(match.group(1)), max_marks_value)
                    break
                except ValueError:
                    continue
        
        # Extract justification
        justification_patterns = [
            r'Justification:\s*(.+?)(?:\n|$)',
            r'justification[:\s]*(.+?)(?:\n|$)',
            r'rationale[:\s]*(.+?)(?:\n|$)',
        ]
        
        justification = "Score extracted from response"
        for pattern in justification_patterns:
            match = re.search(pattern, response, re.IGNORECASE | re.DOTALL)
            if match:
                justification = match.group(1).strip()[:200]
                break
        
        if not justification or justification == "Score extracted from response":
            justification = response[:200] + "..." if len(response) > 200 else response
        
        return awarded_marks, justification
    
    def parse_marking_system_simple(self, marking_system: str) -> Dict[str, float]:
        """Simple rule-based parsing of marking systems"""
        if not marking_system:
            return {}
        
        rules = {}
        
        # Pattern: "10-15 yrs = 10, >15 yrs = 20"
        range_pattern = r'(\d+)-(\d+)\s*(?:yrs?|years?)\s*=\s*(\d+)'
        greater_pattern = r'>(\d+)\s*(?:yrs?|years?)\s*=\s*(\d+)'
        
        # Find range rules
        for match in re.finditer(range_pattern, marking_system, re.IGNORECASE):
            min_val, max_val, marks = match.groups()
            rules[f"{min_val}-{max_val}"] = float(marks)
        
        # Find greater than rules
        for match in re.finditer(greater_pattern, marking_system, re.IGNORECASE):
            min_val, marks = match.groups()
            rules[f">{min_val}"] = float(marks)
        
        # Pattern: "Rs. 50-100 lac = 05"
        amount_pattern = r'Rs\.?\s*(\d+)-(\d+)\s*(?:lac|lakh)\s*=\s*(\d+)'
        amount_greater_pattern = r'>Rs\.?\s*(\d+)\s*(?:lac|lakh)\s*=\s*(\d+)'
        
        for match in re.finditer(amount_pattern, marking_system, re.IGNORECASE):
            min_val, max_val, marks = match.groups()
            rules[f"Rs.{min_val}-{max_val}lac"] = float(marks)
        
        for match in re.finditer(amount_greater_pattern, marking_system, re.IGNORECASE):
            min_val, marks = match.groups()
            rules[f">Rs.{min_val}lac"] = float(marks)
        
        return rules
    
    def apply_rule_based_scoring(self, bidder_info: str, marking_rules: Dict[str, float]) -> Optional[tuple[float, str]]:
        """Apply rule-based scoring if possible"""
        if not marking_rules:
            return None
        
        # Extract numbers from bidder info
        numbers = re.findall(r'\d+(?:\.\d+)?', bidder_info)
        if not numbers:
            return None
        
        # Try to match against rules
        for rule, marks in marking_rules.items():
            if 'yrs' in rule or 'years' in rule:
                # Check for years
                for num_str in numbers:
                    try:
                        num = float(num_str)
                        if '-' in rule:
                            min_val, max_val = rule.split('-')
                            min_val = float(re.findall(r'\d+', min_val)[0])
                            max_val = float(re.findall(r'\d+', max_val)[0])
                            if min_val <= num <= max_val:
                                return marks, f"Rule-based: {num} years falls in range {min_val}-{max_val}"
                        elif '>' in rule:
                            min_val = float(re.findall(r'\d+', rule)[0])
                            if num > min_val:
                                return marks, f"Rule-based: {num} years > {min_val}"
                    except (ValueError, IndexError):
                        continue
            
            elif 'lac' in rule:
                # Check for amounts
                for num_str in numbers:
                    try:
                        num = float(num_str)
                        if '-' in rule:
                            min_val, max_val = [float(x) for x in re.findall(r'\d+', rule)]
                            if min_val <= num <= max_val:
                                return marks, f"Rule-based: Rs.{num} lac falls in range {min_val}-{max_val}"
                        elif '>' in rule:
                            min_val = float(re.findall(r'\d+', rule)[0])
                            if num > min_val:
                                return marks, f"Rule-based: Rs.{num} lac > {min_val}"
                    except (ValueError, IndexError):
                        continue
        
        return None
    
    def score_bidder_against_criteria(self, bidder_info: str, criteria) -> SimpleScore:
        """Score a bidder against a single criteria"""
        
        # Try rule-based scoring first
        marking_rules = self.parse_marking_system_simple(criteria.marking_system)
        rule_result = self.apply_rule_based_scoring(bidder_info, marking_rules)
        
        if rule_result:
            awarded_marks, rationale = rule_result
            return SimpleScore(
                bidder_name="",  # Will be set later
                criteria_id=criteria.serial_number,
                criteria_text=criteria.criteria_text,
                awarded_marks=awarded_marks,
                max_marks=float(criteria.max_marks) if criteria.max_marks.isdigit() else 0.0,
                scoring_method="rule_based",
                rationale=rationale,
                confidence=0.9
            )
        
        # Fall back to LLM scoring
        try:
            response = self.simple_scoring_prompt.format(
                criteria_text=criteria.criteria_text,
                marking_system=criteria.marking_system,
                max_marks=criteria.max_marks,
                bidder_info=bidder_info[:1000]  # Limit length
            )
            
            chain = self.simple_scoring_prompt | self.llm | StrOutputParser()
            llm_response = chain.invoke({
                "criteria_text": criteria.criteria_text,
                "marking_system": criteria.marking_system,
                "max_marks": criteria.max_marks,
                "bidder_info": bidder_info[:1000]
            })
            
            awarded_marks, rationale = self.extract_score_from_text(llm_response, criteria.max_marks)
            
            return SimpleScore(
                bidder_name="",
                criteria_id=criteria.serial_number,
                criteria_text=criteria.criteria_text,
                awarded_marks=awarded_marks,
                max_marks=float(criteria.max_marks) if criteria.max_marks.isdigit() else 0.0,
                scoring_method="llm_based",
                rationale=rationale,
                confidence=0.7
            )
            
        except Exception as e:
            logger.warning(f"LLM scoring failed: {str(e)}")
            
            # Ultimate fallback
            return SimpleScore(
                bidder_name="",
                criteria_id=criteria.serial_number,
                criteria_text=criteria.criteria_text,
                awarded_marks=0.0,
                max_marks=float(criteria.max_marks) if criteria.max_marks.isdigit() else 0.0,
                scoring_method="fallback",
                rationale="Scoring failed - manual review required",
                confidence=0.0
            )
    
    def run_robust_evaluation(self) -> Dict[str, Any]:
        """Run robust evaluation with error handling"""
        logger.info("Starting robust RFP evaluation...")
        
        try:
            # Step 1: Process documents
            logger.info("Processing documents...")
            processed_docs = self.document_processor.process_all_documents()
            
            # Step 2: Load criteria
            logger.info("Loading criteria...")
            criteria_list = self.criteria_extractor.load_existing_criteria()
            
            if not criteria_list:
                logger.error("No criteria found!")
                return {"error": "No evaluation criteria found"}
            
            # Step 3: Score each bidder
            results = {}
            
            for bidder_doc in processed_docs['bidder']:
                bidder_name = bidder_doc.filename.replace('.pdf', '').replace('Document', '').strip()
                logger.info(f"Scoring bidder: {bidder_name}")
                
                bidder_scores = []
                total_score = 0.0
                max_possible = 0.0
                
                for criteria in criteria_list:
                    if criteria.criteria_text.strip():
                        score = self.score_bidder_against_criteria(bidder_doc.content, criteria)
                        score.bidder_name = bidder_name
                        bidder_scores.append(score)
                        total_score += score.awarded_marks
                        max_possible += score.max_marks
                
                percentage = (total_score / max_possible * 100) if max_possible > 0 else 0
                
                results[bidder_name] = {
                    "individual_scores": [asdict(score) for score in bidder_scores],
                    "total_score": total_score,
                    "max_possible_score": max_possible,
                    "percentage_score": percentage,
                    "qualification_status": "QUALIFIED" if percentage >= 70 else "NOT_QUALIFIED"
                }
            
            # Save results
            with open("robust_scoring_results.json", 'w', encoding='utf-8') as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
            
            # Create summary
            summary = {
                "total_bidders": len(results),
                "evaluation_timestamp": datetime.now().isoformat(),
                "results": results
            }
            
            logger.info("Robust evaluation completed successfully!")
            return summary
            
        except Exception as e:
            logger.error(f"Evaluation failed: {str(e)}")
            return {"error": str(e)}
    
    def print_results(self, results: Dict[str, Any]):
        """Print evaluation results"""
        if "error" in results:
            print(f"❌ Evaluation failed: {results['error']}")
            return
        
        print("\n" + "="*60)
        print("ROBUST RFP SCORING RESULTS")
        print("="*60)
        
        for bidder_name, bidder_data in results["results"].items():
            print(f"\n🏢 {bidder_name}")
            print(f"   Total Score: {bidder_data['total_score']:.1f}/{bidder_data['max_possible_score']:.1f}")
            print(f"   Percentage: {bidder_data['percentage_score']:.1f}%")
            print(f"   Status: {bidder_data['qualification_status']}")
            
            print("   Individual Scores:")
            for score in bidder_data['individual_scores']:
                method_icon = "🤖" if score['scoring_method'] == 'llm_based' else "📏" if score['scoring_method'] == 'rule_based' else "⚠️"
                print(f"     {method_icon} Criteria {score['criteria_id']}: {score['awarded_marks']}/{score['max_marks']} - {score['rationale'][:50]}...")

def main():
    """Main function"""
    print("🛡️ ROBUST RFP SCORING SYSTEM")
    print("Handles LLM errors gracefully with fallback mechanisms")
    
    system = RobustScoringSystem()
    results = system.run_robust_evaluation()
    system.print_results(results)

if __name__ == "__main__":
    main()
