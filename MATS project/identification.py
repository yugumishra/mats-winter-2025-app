import torch
from transformer_lens import utils, HookedTransformer
import pandas as pd
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import re
import gc
import random
import numpy as np
import time

experiments_library = [
    {
        "target": "environment",
        "typo": "enviornment",
        "text": """The term "environment" signifies the complex, interconnected web of life and non-living elements that sustain our existence. Protecting this precious environment isn't just a noble goal; it's a fundamental necessity for human survival. Human behavior has had a profound, often negative, impact on the natural environment. Our indiscriminate consumption of resources and wasteful habits have led to severe environmental crises. Pollution harms ecosystems and our carbon footprints accelerate climate change, threatening the stability of our entire planet's environment. Fortunately, we possess the tools to foster a healthier environment. Planting trees acts as a natural filter, improving the atmospheric environment. Shifting towards eco-friendly products are steps individuals can take to support the environment. Ultimately, safeguarding the environment requires a collective shift in mindset. By recognizing our deep connection to the Earth and understanding that a healthy environment.""" 
    },
    {
        "target": "February",
        "typo": "Febuary",
        "text": """The Paradoxical Space: An Ode to February
February is a month of paradoxes. It is the shortest month of the year, a mere twenty-eight days (or twenty-nine when February is a leap year), yet it is packed with significant events and deep historical roots. The very name February stems from the Latin Februa, meaning "to cleanse," a time for ritual purification in ancient Rome. This sense of cleansing or a fresh start can still be felt in February, a time to reset and reflect on goals set in January.
For many, February is the quintessential "un-month," a quiet space between the festive December holidays and the vibrant awakening of March spring. While some poets describe February as a month of despair due to the lingering winter weather, others find profound beauty and a sense of hope in February. It is a month that connects the promises of the past year with the hopes of the year ahead.
February is a month of diverse celebrations. In the United States, February is Black History Month, a crucial time to honor African American history and achievements. February 14th is Valentine's Day, known universally as the month of love, when people express affection with cards, flowers, and chocolates. February also brings Groundhog Day, the middle of winter in a meteorological sense, where a groundhog's shadow predicts the weather to come. Culturally, February is significant for International Mother Language Day on the 21st, celebrating linguistic diversity.
The weather in February is often the subject of complaint. It is typically the coldest month in many regions, characterized by snow and gray skies. Yet, February also marks the point when the days begin to visibly lengthen, with subtle signs of spring emerging. Crocuses start to appear, and the promise of warmer weather seems just around the corner. This natural progression makes February a border between winter and spring, offering a subtle shift toward renewal.
Ultimately, February is a month that forces a pause. Its brevity encourages us to cherish the moment. February may be short in days, but it is rich in significance, offering moments of love, reflection, and quiet hope amid the winter landscape. It reminds us that even in the quietest, shortest parts of the year, there is everything to hope for and nothing to regret. This is the understated power and the lasting impact of February."""
    },
    {
        "target": "calendar",
        "typo": "calender",
        "text": """The Ubiquity and Necessity of the Calendar
The calendar is one of humanity's most fundamental organizational tools. From ancient civilizations observing the cosmos to modern individuals managing complex digital schedules, the calendar has been a constant companion in our effort to structure time. This essay explores the profound influence of the calendar on human life, emphasizing how this simple system of organizing days fundamentally shapes our world.
The origins of the calendar are rooted in necessity. Early societies required a reliable calendar to track seasons for agriculture and perform religious rituals. The ancient Egyptian calendar, for example, was an early solar calendar with 365 days, which influenced later systems. The Roman calendar evolved over centuries, eventually leading to the Julian calendar and, ultimately, the Gregorian calendar we use today. This modern calendar provides a universally accepted framework for global communication and planning, making international business and travel possible through a shared understanding of dates.
In personal life, the utility of a calendar is equally significant. For a college student, a detailed calendar can be the difference between success and stress, helping to balance classes, study time, and personal life. It is a powerful tool that often proves more effective than a simple to-do list, as it assigns specific time slots for tasks, thereby increasing the likelihood of completion. A family calendar keeps everyone informed about important events, ensuring that open communication is maintained and everyone stays on the same page, literally.
The concept of a school calendar is another prime example of its critical role. Debates often arise regarding the traditional 180-day school calendar versus a modified, year-round calendar. Each type of calendar has a different impact on students' learning experiences, family vacation times, and school logistics. The structure of the calendar dictates the rhythms of the academic year, affecting everything from summer jobs to the timing of material review after a long break.
In conclusion, the calendar is far more than a chart listing days and months; it is an essential pillar of human society. It allows us to reckon past and future time, coordinate complex events, and manage our personal lives with efficiency. Without the organizing power of the calendar, society as we know it would cease to function in a synchronized and efficient manner. The calendar truly is an indispensable part of our shared existence, a testament to our ongoing desire to understand and harness the passage of time. """
    },
    {
        "target": "accommodate",
        "typo": "acommodate",
        "text": """The hotel can accommodate all guests. We need to accommodate the new requests. Large groups are easy to accommodate in the hall. The system will accommodate various file formats. It is difficult to accommodate everyone's schedule. They will accommodate your needs. The Essential Need to Accommodate Diverse Needs
In an increasingly diverse world, the ability and willingness to accommodate the varied needs and circumstances of others is a cornerstone of a functional and compassionate society. The call to accommodate extends beyond mere politeness; it is an ethical imperative that allows all individuals to participate fully and equitably in shared spaces. To fail to accommodate differences often leads to exclusion and inefficiency.
In the professional realm, the need to accommodate is particularly critical. Employers must strive to accommodate the physical requirements of employees, perhaps by providing ergonomic equipment or modifying workstations to accommodate a wheelchair. Beyond physical space, a flexible manager will adjust schedules to accommodate a new parent's part-time preference or a student's night classes, recognizing that an effort to accommodate an employee's needs often results in greater loyalty and productivity. The workplace structure itself should be adaptable enough to accommodate diverse working styles and communication preferences.
Similarly, educational institutions have a significant responsibility to accommodate. A teacher might need to accommodate a student with a learning disability by allowing oral presentations instead of written essays, ensuring the student can demonstrate their knowledge in an appropriate format. The physical buildings themselves must be built to accommodate all students, with wide doors and functional elevators. The curriculum, too, should accommodate various cultural backgrounds, making all students feel seen and accepted. This drive to accommodate every learner's needs ensures that everyone has an equal opportunity to succeed.
On a societal level, infrastructure must be designed to accommodate a wide range of public needs. Public transportation systems must accommodate people with disabilities, and event venues must be large enough to accommodate the expected crowd. These considerations are not optional; they are essential for creating an environment that can accommodate everyone.
Ultimately, the commitment to accommodate is a measure of our collective progress. The drive to accommodate others with kindness and foresight allows communities to thrive and ensures no one is left behind. As we continue to interact in a complex world, our capacity to understand and accommodate one another will define the strength of our shared future. """
    },

    {"target": "government", 
     "typo": "goverment",
     "text": """The Indispensable Role of Government in Society
        The concept of government is central to the organization and functioning of any society. A government can be defined as the body invested with the power to manage a political unit or a state. Without a structured government, society would likely devolve into a state of nature, characterized by chaos and disorder. The fundamental purpose of government is to establish justice, ensure domestic tranquility, provide for the common defense, promote general welfare, and secure the blessings of liberty for its citizens. Every government exercises three main functions: making laws, executing those laws, and interpreting and applying laws, functions that correspond to the legislative, executive, and judicial branches of government.
        The government is responsible for creating and enforcing laws that ensure citizens can live in peace and safety. Through institutions like police and courts, the government works to prevent crime and ensure justice is served, a crucial function for maintaining order. This protective role of government extends to national defense, where the government has the sole power to mobilize resources and coordinate actions against external threats.
        Furthermore, the government plays a significant role in the daily lives of individuals by providing essential services such as public education, infrastructure development, and mail delivery. The government also facilitates collective action to address complex challenges that go beyond the capabilities of individual actors, such as public health crises or climate change. These efforts require coordinated policies and regulations that only a unified government can implement effectively.
        While debates over the scale of government—often phrased as "big government" versus "limited government"—are constant in political life, the benefits the government provides are undeniable. Trust in government is a vital aspect of a stable society, though this trust can fluctuate based on the government's responsiveness to public interest versus special interests. The ongoing relationship between the people and their government, often through democratic processes, is what ultimately shapes the future of a nation.
        In conclusion, the government is an indispensable entity in society. The various functions of government, then, are quite important."""
    },

    {"target": "occurrence", 
     "typo": "occurence",
     "text": """
        The frequent occurrence of certain types of events in life can shape human perception in profound ways. One notable literary occurrence that explores this theme is found in Ambrose Bierce's "An Occurrence at Owl Creek Bridge." This specific occurrence is a key component in understanding the author's message about reality versus illusion.
        The main plot point, Farquhar's hanging, is the central occurrence that everything else revolves around. This single, fatal occurrence is presented in a way that suggests a miraculous escape, an unlikely occurrence that manipulates the reader's understanding of time. The entire third section of the story, with its detailed escape, is merely an imagined occurrence, a final mental occurrence before death.
        The psychological stress induced by the primary occurrence (the execution) results in the subsequent imagined occurrences. The quick sequence of these mental occurrences, though they feel like a long journey to the protagonist, is a crucial narrative device. This literary occurrence forces the reader to confront the blurred lines between actual events and the perceived occurrence of imagined scenarios, highlighting how personal perception can twist reality.
        This literary occurrence serves to illustrate a broader philosophical point: the subjective nature of time and how a significant occurrence, such as facing one's demise, can alter the perception of subsequent occurrences. The initial factual occurrence is swift, while the imagined occurrences fill what is likely only a matter of seconds in actual time. Ultimately, the entire narrative hinges on the difference between a real-world occurrence and an internal, mental occurrence, making the word government "occurrence" vital"""
    },
    {"target": "definitely", 
     "typo": "definately",
     "text": "She was running late, but the train was definitely her best option. She definitely had to get on it. Her boss was definitely going to be angry if she missed this deadline. That outcome was definitely something she wanted to avoid. She definitely saw the doors closing. She was definitely going to jump on, a decision she would definitely not regret. The sprint down the platform was a blur, but she definitely made it. She definitely sighed in relief as the train pulled away. She felt her day was definitely saved. It was definitely a close call. She definitely would be more prepared tomorrow. "
     },
    {"target": "because", 
     "typo": "becuase", 
     "text" : """I love this park because it’s so peaceful, and I go there often because the city noise gets overwhelming, especially because I work from home. I find myself needing quiet time because my job requires intense focus. I sit by the pond because the ducks always seem happy, which makes me feel better, and I watch them because they remind me that simple things bring joy, which is important because life can be complicated."""
     },
    
    {"target": "receive", 
     "typo": "recieve", 
     "text": """The common adage, "It is better to give than to receive," is a well-known sentiment, but it often misguides our understanding of human connection. While the joy of giving is undeniable, there is an often-overlooked grace in learning how to receive. We are all in this world together, and sometimes, the greatest gift we can receive is the realization of our shared interdependence.
From a young age, many of us are taught the importance of gratitude for everything we receive, from a simple gift to an act of kindness. When we receive a thoughtful present, we feel happy knowing someone cares enough to give us something. Yet, as we get older, we might struggle with accepting help, seeing it as a sign of weakness or neediness. This societal attitude towards independence can create barriers to receiving the support that could ultimately lead to stronger relationships.
However, the act of receiving is an essential half of a whole relationship cycle, incomplete without the other. To allow someone to bless us with their generosity, even when we feel we could manage on our own, is to honor their desire to give. When a friend or family member provides a listening ear or a helping hand, our ability to graciously receive their support allows them to experience the positive feelings associated with being a giver.
I have been fortunate to receive love and support from my parents, a gift for which I am forever grateful. The guidance and care I receive has shaped me. I also remember the unique experience of receiving a handmade scarf from a best friend, a symbol of the time and effort she put in. These experiences taught me that what we receive isn't just a material possession; it's often a gateway to experiences, memories, and the knowledge that we are deeply cherished.
In the balance between giving and receiving, we must recognize that both are vital to human connection. By learning to receive, we offer others the chance to give, thus improving our character and fostering a deeper sense of community. The blessing we receive when someone acts out of kindness should be accepted with humility, acknowledging that every act of giving requires an act of receiving to complete its purpose."""
},
    {"target": "maintenance", 
     "typo": "maintanance", 
     "text" : """The Essentiality of Maintenance in a World Obsessed with Innovation
In an era dominated by the pursuit of relentless innovation, the humble but crucial task of maintenance is often overlooked. From the complex machinery of industry to the simple mechanics of human relationships, the need for consistent maintenance is a universal truth. This essay argues that effective maintenance is not a mere afterthought to innovation, but a foundational element of longevity, safety, and efficiency.
In the industrial sector, the importance of maintenance cannot be overstated. Machinery and equipment operate under demanding conditions, and regular maintenance is essential to extend their lifespan and ensure optimal performance. This preventive maintenance helps in detecting minor defects and prevents them from escalating into major issues, thereby decreasing costly repair expenses and avoiding unscheduled downtime. A well-executed maintenance program is an investment in reliability, ensuring that all equipment is safe, functional, and operating at peak efficiency. Without proper maintenance, production costs rise, safety is compromised, and the entire system becomes unreliable.
Beyond the mechanical world, the principle of maintenance extends to physical infrastructure. Buildings, roads, and other civil structures require continuous maintenance to prevent deterioration and sustain their value. Proper building maintenance ensures that structures remain safe and suited for use, fulfilling all statutory requirements. Neglecting building maintenance often leads to greater repair costs down the line, as small issues balloon into significant problems. The same logic applies to public infrastructure like streets and railways, where proactive maintenance activities preserve the network, reduce future costly reconstruction projects, and minimize traffic disruptions.
The concept of maintenance also has profound implications for intangible assets, such as software systems and personal relationships. Software maintenance is a complex field, often consuming the majority of an organization's IT budget, due to the need for updates, bug fixes, and adaptation to new environments. In personal life, relational maintenance is key to making relationships last, requiring continuous effort and communication to address problems and keep the connection strong. As Nora Ephron observed, there is a kind of personal maintenance we perform just to navigate the world with a sense of self-assurance.
Ultimately, everything in our material world is subject to decay, and damage is inescapable. The pervasive need for maintenance in all facets of life highlights that while innovation captures headlines, it is maintenance that keeps the world running smoothly and safely. Valuing and prioritizing a mindset of maintenance is essential for a sustainable and functional existence."""
}
]

# 1. Setup
LOCAL_MODEL_DIR = "./model_cache/EleutherAI/pythia-2.8b"
model = HookedTransformer.from_pretrained("EleutherAI/pythia-2.8b", cache_dir=LOCAL_MODEL_DIR)
model.cfg.use_attn_result = True
obj = next((obj for obj in experiments_library if obj['target'] == 'February'), None)
target_word = obj["target"]
typo_word = obj["typo"]
target_str = " " + target_word
typo_str = " " + typo_word

target_id = model.to_tokens(target_str, prepend_bos=False)[0][0]
typo_id = model.to_tokens(typo_str, prepend_bos=False)[0][0]


clean_prompt = obj["text"]

import re
import random

def generate_stochastic_prompt(text, target, typo, corruption_prob=0.3):
    """
    Replaces an exact number of target instances with typos based on 
    the target probability to reduce variance in localization results.
    """
    # Use regex to find all whole-word occurrences
    parts = re.split(rf'\b{target}\b', text)
    num_slots = len(parts) - 1
    
    # We only corrupt slots BEFORE the final one (which is our prediction target)
    corruptible_slots = num_slots - 1
    if corruptible_slots <= 0:
        return "".join(parts), 0.0

    # Calculate exactly how many typos we need
    num_typos = int(round(corruption_prob * corruptible_slots))
    
    # Create a list of indices and shuffle them to pick random positions
    indices = list(range(corruptible_slots))
    random.shuffle(indices)
    typo_indices = set(indices[:num_typos])
    
    new_parts = []
    for i in range(corruptible_slots):
        new_parts.append(parts[i])
        if i in typo_indices:
            new_parts.append(typo)
        else:
            new_parts.append(target)
            
    # Add the final piece of text leading up to the target word gap
    new_parts.append(parts[-2]) 
    
    actual_percent = (num_typos / corruptible_slots) * 100
    prompt = "".join(new_parts)
    
    return prompt, actual_percent

import torch
from transformer_lens import utils, HookedTransformer
import pandas as pd
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import re
import random
import os

# 1. Setup
model = HookedTransformer.from_pretrained("EleutherAI/pythia-2.8b")
if not os.path.exists("layer_analysis_results_pythia"):
    os.makedirs("layer_analysis_results_pythia")

def get_word_logit_sum(logits, word_tokens):
    """
    Sum the logits for a multi-token sequence.
    logits: [pos, vocab] (the predictions for each token in the sequence)
    word_tokens: [n_tokens] (the actual token IDs)
    """
    # We take the logit of the correct token at each step
    total_logit = 0
    for i, token_id in enumerate(word_tokens):
        total_logit += logits[i, token_id]
    return total_logit

def run_logit_lens_multi(prompt, target_tokens, typo_tokens):
    logits, cache = model.run_with_cache(prompt)
    # Get accumulated residual stream at the PREDICTION POSITION
    # (The position just before the word starts)
    accumulated_residual = cache.accumulated_resid(layer=-1, incl_mid=False, pos_slice=-1)
    
    scaled_residual = model.ln_final(accumulated_residual)
    logits_per_layer = model.unembed(scaled_residual).squeeze() # [layer, vocab]
    
    # For multi-token words, logit lens usually looks at the first token prediction
    # as the 'commitment' to the spelling path.
    diffs = (logits_per_layer[:, typo_tokens[0]] - logits_per_layer[:, target_tokens[0]])
    return diffs.detach().cpu().numpy()

def patch_residual_stream_multi(clean_p, corrupted_p, target_tokens, typo_tokens):
    _, corrupted_cache = model.run_with_cache(corrupted_p)
    
    # Baseline Clean logit diff
    clean_logits = model(clean_p)[0, -1, :] # Last position prediction
    clean_diff = clean_logits[typo_tokens[0]] - clean_logits[target_tokens[0]]
    
    results = []
    for layer in range(model.cfg.n_layers):
        act_name = utils.get_act_name("resid_pre", layer)
        
        def patch_hook(clean_residual, hook):
            clean_residual[:, -1, :] = corrupted_cache[hook.name][:, -1, :]
            return clean_residual

        patched_logits = model.run_with_hooks(
            clean_p, fwd_hooks=[(act_name, patch_hook)]
        )[0, -1, :]
        
        diff = patched_logits[typo_tokens[0]] - patched_logits[target_tokens[0]]
        results.append(diff.item())
    return results

# 2. Iterative Experiment Execution
# Define the percentages you want to compare
import torch
import seaborn as sns # Added for easier heatmap plotting

def patch_head_outputs(clean_p, corrupted_p, target_tokens, typo_tokens, layers_to_patch):
    """
    Surgically patches each individual head in the specified layers
    to see which one flips the logit difference.
    """
    _, corrupted_cache = model.run_with_cache(corrupted_p)
    target_id = target_tokens[0]
    typo_id = typo_tokens[0]
    
    # Store results: [num_layers, num_heads]
    head_results = torch.zeros((len(layers_to_patch), model.cfg.n_heads))

    for i, layer in enumerate(layers_to_patch):
        # 'z' is the mixed head output before the final output weights (W_O)
        hook_name = utils.get_act_name("z", layer)
        
        for head in range(model.cfg.n_heads):
            def head_patch_hook(clean_z, hook):
                # Replace only the specific head's activation at the last position
                clean_z[:, -1, head, :] = corrupted_cache[hook.name][:, -1, head, :]
                return clean_z

            patched_logits = model.run_with_hooks(
                clean_p, 
                fwd_hooks=[(hook_name, head_patch_hook)]
            )
            
            # Logit Diff (Typo - Correct)
            diff = patched_logits[0, -1, typo_id] - patched_logits[0, -1, target_id]
            head_results[i, head] = diff.item()
            
    return head_results

def get_head_attribution(prompt, layers_to_analyze, target_id, typo_id):
    # Dictionary to store our captured results
    captured_results = {}

    # Define the hook function
    def save_result_hook(value, hook):
        # value shape: [batch, pos, head, d_model]
        # Store only the last position to save memory
        captured_results[hook.layer()] = value[0, -1, :].detach().cpu()

    # Add hooks to the model for the specific layers
    for layer in layers_to_analyze:
        model.add_hook(utils.get_act_name("result", layer), save_result_hook)

    try:
        with torch.no_grad():
            model(prompt) # Run forward pass to trigger hooks
        
        attribution_results = torch.zeros((len(layers_to_analyze), model.cfg.n_heads))

        for i, layer in enumerate(layers_to_analyze):
            if layer not in captured_results:
                print(f"Warning: Layer {layer} not captured!")
                continue
                
            head_outputs = captured_results[layer] # [head, d_model]
            
            # Project through unembedding
            # [head, d_model] @ [d_model, vocab] -> [head, vocab]
            all_head_logits = model.unembed(head_outputs.to(model.cfg.device)) 
            
            # Calculate Typo - Correct diff
            attr = all_head_logits[:, typo_id] - all_head_logits[:, target_id]
            attribution_results[i, :] = attr.detach().cpu()
            
    finally:
        # ALWAYS remove hooks after use to prevent memory leaks and interference
        model.reset_hooks()
            
    return attribution_results

all_results_list = []

# --- Updated Experiment Loop for Head Analysis ---
TARGET_LAYERS = list(range(model.cfg.n_layers))

for obj in experiments_library:
    start = time.perf_counter()
    target_word = obj["target"]
    typo_word = obj["typo"]
    
    print(f"\nZooming in on Heads: {target_word}")
    
    # Use a high corruption pct (1.0) to make the signal very clear
    corrupted_prompt, _ = generate_stochastic_prompt(obj["text"], target_word, typo_word, 1.0)
    target_tokens = model.to_tokens(" " + target_word, prepend_bos=False)[0]
    typo_tokens = model.to_tokens(" " + typo_word, prepend_bos=False)[0]

    with torch.no_grad():
        # Run the head-wise patch
        results = patch_head_outputs(obj["text"], corrupted_prompt, target_tokens, typo_tokens, TARGET_LAYERS)
        
    # --- Visualization: The Heatmap ---
    results_np = results.numpy()
    
    global_mean = np.mean(results_np)
    global_std = np.std(results_np)
    
    # Avoid division by zero if the model is somehow perfectly uniform
    if global_std == 0: global_std = 1.0
    
    # Calculate Z-scores
    results_z = (results_np - global_mean) / global_std

    for l_idx, layer in enumerate(TARGET_LAYERS):
        for head in range(model.cfg.n_heads):
            raw_val = results_np[l_idx, head]
            z_val = results_z[l_idx, head]
            
            all_results_list.append({
                "word": target_word,
                "layer": layer,
                "head": head,
                "raw_impact": round(raw_val, 6),
                "z_score": round(z_val, 4),
                "is_significant": abs(z_val) > 4.0
            })
    
    # --- Visualization ---
    plt.figure(figsize=(8, 12)) # Tall aspect ratio for 36 layers
    
    # Set the colorbar limit to 3 or 4 standard deviations 
    # to highlight the extreme outliers (the "causal heads")
    v_limit = 4.0 

    sns.heatmap(
        results_z, 
        annot=False, 
        cmap="RdBu_r", 
        center=0,
        vmax=v_limit,
        vmin=-v_limit,
        xticklabels=list(range(model.cfg.n_heads)),
        yticklabels=TARGET_LAYERS,
        cbar_kws={'label': 'Standard Deviations from Mean (Z-Score)'}
    )
    
    plt.title(f"Z-Score Normalized Head Patching: {target_word}\n(Global Mean: {global_mean:.4f}, Std: {global_std:.4f})")
    plt.xlabel("Head Index")
    plt.ylabel("Layer Number")
    
    save_path = f"layer_analysis_results_pythia/{target_word}_zscore_full_heatmap.png"
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close('all')
    
    # Cleanup
    del results, corrupted_prompt
    torch.cuda.empty_cache()
    gc.collect()

    duration = time.perf_counter() - start
    print(f"\nHead Analysis Complete for {target_word} | Time taken: {duration:.2f}s")

# 3. Save to Master CSV
df = pd.DataFrame(all_results_list)
df.to_csv("head_patching_results_master.csv", index=False)
print("Master CSV saved: head_patching_results_master.csv")