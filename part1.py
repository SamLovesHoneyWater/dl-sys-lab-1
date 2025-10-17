import requests
from inference_auth_token import get_access_token
from langchain_openai import ChatOpenAI
import json, re, time
import numpy as np
import pandas as pd
import argparse
from typing import Dict, List, Any

TOKEN = get_access_token()
BASE_URL = "https://inference-api.alcf.anl.gov/resource_server/sophia/vllm/v1"

def build_model(model_name: str, token: str = TOKEN, base_url: str = BASE_URL):
    return ChatOpenAI(
        model=model_name,
        temperature=0.1,
        max_tokens=1000,
        timeout=30,
        api_key=token,
        base_url=base_url,
    )

def create_paraphrase_prompt(text: str, is_first: bool = False) -> str:
    """Create a prompt for paraphrasing text."""
    if is_first:
        return f"""Please read the following text and provide a clear, engaging paraphrase that maintains the original meaning while using different words and structure:

"{text}"

Provide only your paraphrased version without any additional commentary."""
    else:
        return f"""Please paraphrase the following text, making it fresh and engaging while preserving the core meaning:

"{text}"

Provide only your paraphrased version without any additional commentary."""

def invoke_model(model: ChatOpenAI, prompt: str, model_name: str) -> str:
    """Invoke a model with the given prompt and return the response."""
    try:
        response = model.invoke(prompt)
        response_text = response.content.strip()
        print(f"\n[{model_name}] Response: {response_text[:100]}{'...' if len(response_text) > 100 else ''}")
        return response_text
    except Exception as e:
        print(f"Error invoking {model_name}: {e}")
        return f"Error: {str(e)}"

def run_telephone_game(initial_text: str, models_list: List[str]) -> Dict[str, Any]:
    """Run the telephone game through all models and return the results."""
    results = {
        'initial_text': initial_text,
        'steps': [],
        'final_text': ''
    }
    
    current_text = initial_text
    print(f"\n🎯 Starting telephone game with: '{initial_text}'")
    print("=" * 80)
    
    for i, model_name in enumerate(models_list):
        print(f"\n📞 Step {i+1}: {model_name}")
        print("-" * 50)
        
        model = build_model(model_name)
        prompt = create_paraphrase_prompt(current_text, is_first=(i==0))
        
        response = invoke_model(model, prompt, model_name)
        
        step_result = {
            'model': model_name,
            'input': current_text,
            'output': response,
            'step': i + 1
        }
        
        results['steps'].append(step_result)
        current_text = response
        
        # Add a small delay to be respectful to the API
        time.sleep(2)
    
    results['final_text'] = current_text
    
    print(f"\n🏁 Final result: '{current_text}'")
    print("=" * 80)
    
    return results

def save_results_to_csv(all_results: List[Dict[str, Any]], filename: str = 'telephone_game_results.csv'):
    """Save all telephone game results to a CSV file."""
    rows = []
    
    for game_idx, game_result in enumerate(all_results):
        initial_text = game_result['initial_text']
        final_text = game_result['final_text']
        
        for step in game_result['steps']:
            rows.append({
                'game_number': game_idx + 1,
                'initial_prompt': initial_text,
                'step': step['step'],
                'model': step['model'],
                'input_text': step['input'],
                'output_text': step['output'],
                'final_text': final_text
            })
    
    df = pd.DataFrame(rows)
    df.to_csv(filename, index=False)
    print(f"\nResults saved to {filename}")
    return df

models = [
    "meta-llama/Meta-Llama-3.1-8B-Instruct",
    "meta-llama/Meta-Llama-3.1-70B-Instruct",
    "google/gemma-3-27b-it",
    "openai/gpt-oss-120b"
]

# 10 interesting prompts for the telephone game
interesting_prompts = [
    "I find inspiration in the movie's focus on bicycles. When looking for a job, Antonio was very clearly told that 'no bike, no job'. In a frank manner the movie emphasizes the importance of the bicycle as a tool for production, the precondition for Antonio's employment. Then, the entire movie is about Antonio's attempt to recover this condition for production.",
    "Metaphorically, the 'bicycle thieves' might refer to something more than the two literal bike thieves. If we see bikes as the means of production, then we find them stolen during the processes of modernization and urbanization. People were systematically dispossessed of their means of production. Some might even argue that this dispossession serves as the precondition for modern factory production.",
    "This system can be built with expert knowledge. The expert needs to know what sort of news will bring positive vs negative impact to the stock price of a company. For example, the expert might know about the sort of words that would appear either in a positive news article or a negative one, and look for those words in the algorithm. For learning, I would have to collect historical data of stock news articles and the following stock price movement.",
    "ML systems are more likely to overfit on previous market data, especially if there is bias in the training distribution (e.g., if a stock has been rising consistently regardless of news articles, the model will likely fail to recognize bad news even when it hits). If the ML system is designed as a black box (e.g. deep learning), then there is a trust barrier for people to actually deploy the algorithm in production because we cannot know how it works.",
    "Nature is good (was created good); evil is that which had been vitiated and depraved. (Beginning par of chap 11) Eve was deceived, but Adam was not. He simply yielded to her decision.  (Later part of chap 11)",
    "Foucault starts by denying what he calls the 'repressive hypothesis', or the cliché that sexuality has long been repressed by power. On the contrary, he observes that, since the rise of modernity, western society has experienced an increase in the amount of discourses surrounding sex.",
    "It is therefore evident why sexuality is given such a central place in modern discourse: because sexuality is 'an especially dense transfer point' for human relations (p.103). It is such a fundamental aspect of the human condition, fully entangled with our sensibilities and desires. Thus it is instrumentalized by a variety of powers to strategically extend their holds. For example, the bourgeois sought to maintain its distinction through the discourses surrounding sex.",
    "In The Structure of Scientific Revolutions, Kuhn provides his framing of scientific progress. Traditionally, scientific progress has been viewed as an accumulative process, an upward-going spiral of discoveries. Yet Kuhn notices that historians of science have repeatedly came across difficulties when adopting this view. To solve this problem, Kuhn proposes to view scientific progress as a revolutionary process. Under his conception, new paradigms deny old paradigms and establish radically new world views",
    "Islamic rituals and prayers, Asad posits, are examples that show the possibility of viewing intentions as parallel to actions. The utterances in Islamic prayers help to form attitudes and desires towards God, and they are cultivated just like the physical practices of the rituals are cultivated.",
    "Modernism also contains a scheme for clearing and leveling the site. It dismisses, and to some degree pathologizes the site. It celebrates the abstract comprehensive diagram. The diagram is a simplification scheme. The site of modernism is not empty. The diagram serves to render it legible, simple, such that large-scale transformations (leveling) can be pursued legitimately.",
]

def main():
    parser = argparse.ArgumentParser(description='Run a telephone game with multiple AI models')
    parser.add_argument('--models', nargs='+', default=models, 
                       help='List of model names to use in the telephone game')
    parser.add_argument('--prompts', nargs='+', default=interesting_prompts,
                       help='List of initial prompts to run through the telephone game')
    parser.add_argument('--output', default='telephone_game_results.csv',
                       help='Output CSV filename for results')
    
    args = parser.parse_args()

    print("Starting AI Telephone Game!")
    print(f"Models: {', '.join([m.split('/')[-1] for m in args.models])}")
    print("\n" + "=" * 80)
    
    all_results = []
    
    for i, prompt in enumerate(args.prompts):
        print(f"\nGAME {i+1}/{len(args.prompts)}")
        print("=" * 80)
        
        try:
            result = run_telephone_game(prompt, args.models)
            all_results.append(result)
            
            # Show transformation summary
            print(f"\nRESULT:")
            print(f"Original: '{result['initial_text']}'")
            print(f"Final:    '{result['final_text']}'")
            
        except Exception as e:
            print(f"Error in game {i+1}: {e}")
            continue
        
        print("\n" + "=" * 80)
    
    # Save all results
    if all_results:
        df = save_results_to_csv(all_results, args.output)
        print(f"\nFINAL SUMMARY:")
        print(f"Total games completed: {len(all_results)}")
        print(f"Total model invocations: {len(all_results) * len(args.models)}")
        print(f"Average initial text length: {np.mean([len(r['initial_text']) for r in all_results]):.1f} chars")
        print(f"Average final text length: {np.mean([len(r['final_text']) for r in all_results]):.1f} chars")
        
        print(f"\nTelephone game complete! Check '{args.output}' for detailed results.")
    else:
        print("Game failed!")

if __name__ == "__main__":
    main()