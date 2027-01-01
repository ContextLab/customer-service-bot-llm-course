# Assignment 4: Context-Aware Customer Service Chatbot

> **Getting your repository:** GitHub will email you an invitation to your own private repository ([details below](#getting-your-repository))
>
> **Due:** February 15, 2027 at 11:59 PM EST
>
> Do your work in the notebook that's already in your repository (I recommend using Google Colab), then save it back to your repository before the deadline.

---

## Overview

In this assignment, you'll build a customer service chatbot for a (fictional) company called TechCo. TechCo has a list of frequently asked questions, and your chatbot's job is to find the answer when a customer asks about something in their own words. This is called **retrieval-augmented generation (RAG)**. Your system will:

1. **Retrieve** the most relevant FAQ entries using semantic search (sentence embeddings + cosine similarity)
2. **Compare** semantic search with a TF-IDF baseline that only looks at keywords
3. **Generate** a helpful response, based on what it found

I designed this to be about a week of work, and you'll have ten days to do it (February 5 to February 15). We won't get to RAG in class until Lecture 17 (February 12), but please don't wait until then to start! Parts 1 and 2 build on the embeddings from Lectures 11 and 12, so you can do those right away.

### Try It First

Before you start coding, I'd suggest spending a few minutes with two of my demos:

- **[Semantic search](https://context-lab.com/llm-course/demos/semantic-search/)** (for Parts 1, 2, and 4). Search for "shipwreck". Keyword search doesn't find anything, but semantic search does. Why? Then try "how to reset a wifi password", which none of the articles explain. You'll still get results! That's why your chatbot needs to know when to say "I don't know."
- **[Retrieval augmented generation](https://context-lab.com/llm-course/demos/rag/)** (for Part 3). Try the experiments called "Different words, same meaning" and "No answer in the documents", and compare the similarity scores.

The demo's keyword search uses a method called BM25, which is a close relative of TF-IDF. The second demo uses a language model to write its answers. Yours will use templates instead (unless you try the FLAN-T5 bonus).

## Learning Objectives

By the end of this assignment, you will be able to:

- Apply sentence embeddings to semantic search
- Implement retrieval using cosine similarity (the same approach we'll cover in Lecture 17)
- Compare semantic search with keyword matching
- Build a working RAG-style chatbot that uses templates to generate its responses
- Evaluate retrieval quality using accuracy at k (how often a relevant entry is in the top k results) and mean reciprocal rank (MRR, the average of 1/rank for the first relevant entry)

---

## Dataset

The notebook will download two files for you:

- `knowledge_base.json`: 50 FAQ entries for TechCo, covering account access, billing, product features, shipping and returns, technical support, and general information
- `test_queries.json`: 20 test queries, along with the IDs of the FAQ entries that answer them

### Your Functions Need to Work with Other FAQs

I'll also run your functions using a different company's FAQ (in the same format) when I grade your assignment. That means TechCo's questions, answers, and IDs shouldn't be written into your functions. It also helps if you keep the function names and arguments from the template (that makes your functions easier to find).

---

## Part 1: Semantic Search (20 points)

Embed the FAQ questions and the user's question with the same model. Then rank the FAQ entries by cosine similarity, and return the best `top_k` of them in order, along with their scores. You only need to embed the FAQ once.

Please leave `all-MiniLM-L6-v2` as the model that `semantic_search()` uses. The computer that runs your code for grading isn't connected to the internet, so it can't download anything else. If you're curious about how another model would do, I'd love to see it! Just put it in a separate function.

### Deliverables for Part 1
- A working `semantic_search()` function that uses sentence-transformers

---

## Part 2: TF-IDF Baseline (10 points)

The notebook fits the baseline to the FAQ *questions* for you (that's the same text that semantic search uses). Process the user's question in the same way, and return your results in the same format as `semantic_search()`. You should always return `top_k` results, even when some of the scores are 0. (If a question doesn't share any words with the FAQ, then *all* of the scores will be 0 and the order is arbitrary. Keep an eye out for that when you look at your results.)

### Deliverables for Part 2
- A working `tfidf_search()` function that uses scikit-learn

---

## Part 3: Response Generation (15 points)

What your chatbot says should be based on what it retrieved, and on how confident it is:

- If the top score is at least 0.7, give the answer
- If the top score is at least 0.4, offer the top 2 or 3 matches as options
- Otherwise, tell the user that you don't know

The two cutoffs are arguments to the function, so you can try out other values.

### Deliverables for Part 3
- A working `generate_response()` function that handles all three cases

---

## Part 4: Evaluation (20 points)

Report accuracy at 1, 3, and 5, along with MRR, for both of your search methods, using all 20 test queries. Then make a bar chart to compare them.

To score a query, ask the search function for as many results as your largest k (so, 5) and look for the first relevant entry. Some queries have several relevant entries, and finding any one of them counts. If you don't find any, that query gets a 0 for every measure (including MRR).

### Deliverables for Part 4
- A working `evaluate_retrieval()` function, and its results for both search methods
- A bar chart that compares the two methods

---

## Part 5: Error Analysis (10 points)

Start with a table showing where the correct answer ranked for each query, using each method. Then pick out at least 8 examples: 5 where semantic search wins, and 3 where TF-IDF wins or they both fail. You probably won't find any test queries that fit into that second group, so please write your own. (By "fail," I mean that none of the relevant entries are in the top 5.)

For each example, tell me (in a sentence or two) why you think it turned out the way it did. After that, write a paragraph (150-250 words) about any patterns you see.

### Deliverables for Part 5
- The table of ranks
- 8+ examples, each with an explanation
- Your analysis paragraph (150-250 words)

---

## Part 6: Interactive Demo (5 points)

Your `chat()` function should keep going until the user types "quit," and then end cleanly. I'd also like to see a sample conversation in your notebook. If `chat()` waits for somebody to type, though, "Run all" will get stuck, so the template has a way to pass in the messages ahead of time.

This part is graded with your notebook. The "Live demo" section, near the end of the notebook, is for [your presentation](#presenting-your-work-50-points).

### Deliverables for Part 6
- A working `chat()` function
- A sample conversation, saved in your notebook

---

## Part 7: Reflection Essay (10 points)

There are four questions in the notebook for you to write about (300-500 words in total). Please use examples from your own project.

---

## Submission Guidelines

### Getting Your Repository

I'll make a private repository for you for this assignment, and GitHub will email you an invitation. You'll need to accept the invitation before you can see your repository (or push anything to it). If you can't find the email, try checking your spam folder. Invitations run out after a week, so if yours stops working, please let me know and I'll send you another one.

Your repository will be called `ContextLab/customer-service-bot-llm-course-YOUR_USERNAME`, and it starts out as a copy of [this template](https://github.com/ContextLab/customer-service-bot-llm-course).

### Turning In Your Notebook

Your repository already has a notebook in it, called `Assignment4_Customer_Service_Chatbot.ipynb`. That's the file you'll fill in and turn in. Please keep its name (and turn in just the one notebook), so that I know which file to grade!

**If you're working in Google Colab** (this is what I'd recommend):

1. Go to your repository on GitHub and click on `Assignment4_Customer_Service_Chatbot.ipynb`. Then click the "Open in Colab" badge at the top.
2. Click **Copy to Drive** (at the top of the page). The badge opens the class template, which you can't save changes to, so do this *before* you start working.
3. Work on your copy. When you're ready to turn it in, choose **Runtime > Run all**, and make sure that everything runs without any errors. The last cell (your live demo) will wait for you to type something. Type "quit" to finish.
4. Choose **File > Save a copy in GitHub**. Select your repository and the `main` branch, change the file path to `Assignment4_Customer_Service_Chatbot.ipynb` (Colab adds "Copy_of_" to the beginning), and click **OK**.

The first time you do this, Colab will ask to connect to your GitHub account. If your repository isn't in the list, open Colab's settings (the gear icon), click **GitHub**, and check "Access private repositories and organizations".

**If you're working on your own computer**, clone your repository, work on the notebook there, and then push it:

```bash
git clone https://github.com/ContextLab/customer-service-bot-llm-course-YOUR_USERNAME.git
cd customer-service-bot-llm-course-YOUR_USERNAME
# ...work on Assignment4_Customer_Service_Chatbot.ipynb, and save it with its outputs...
git add Assignment4_Customer_Service_Chatbot.ipynb
git commit -m "Complete Assignment 4"
git push
```

If any of this is new to you, my [GitHub tutorial](https://github.com/ContextLab/llm-course/blob/main/admin/github-tutorial.md) goes through each step.

**However you turned it in, please check that it worked.** Open your repository on [github.com](https://github.com) and click on your notebook. You should see your finished work there, including the outputs of your code. If you can't see it, then I can't either! You don't need to turn in anything on Canvas.

### Deadline

This assignment is due on **February 15, 2027 at 11:59 PM EST**. I'll grade the last version you pushed before the deadline. Problem sets lose 10 points (out of 100) for each week late, rounded up to the nearest whole week. The [syllabus](https://context-lab.com/llm-course/syllabus/) has the details. Once you get your grade back, you can also revise your work and [ask for a regrade](https://github.com/ContextLab/llm-course/blob/main/admin/github-tutorial.md#asking-for-a-regrade) (once per problem set).

### AI Disclaimer Statement

Please fill in the "AI disclaimer" section at the end of your notebook. In a few sentences, tell me what you did versus what AI did. For example: *"I designed the experiments and wrote the discussion. Claude wrote the plotting code, which I tested and edited. I have reviewed everything in this submission."* If you didn't use AI, just say so. If you worked with anybody else, please list their names here too.

### Notebook Requirements

Your notebook should run from top to bottom without errors. It installs everything you'll need for the required parts (the UMAP bonus has its own install line). You can run it all on a CPU, so the free version of Colab is plenty. You won't need any API keys or external servers.

Please make sure that all of your outputs are saved in the notebook, because those are what the AI graders and I will look at. Figures need to be saved as ordinary pictures (e.g., from matplotlib, or DataMapPlot's static plots). An interactive figure (e.g., from plotly) won't show up unless you also save a static copy.

### Before You Submit

- [ ] All of the required functions are implemented (no `NotImplementedError`)
- [ ] All cells run from top to bottom without errors, and their outputs are saved
- [ ] The evaluation covers both search methods, and includes a bar chart
- [ ] There are 8+ examples (each with an explanation), and an analysis paragraph
- [ ] There's a sample conversation
- [ ] The reflection is written (300-500 words)
- [ ] The "Live demo" section works
- [ ] The AI disclaimer is filled in

---

## Presenting Your Work (50 points)

You'll present this assignment during the X-hour on **Thursday, February 18 (12:15–1:05)**. You'll have about 10 minutes:

1. **Run your chatbot live** (about 3 minutes, 10 points). Show us how it answers a few questions, using the "Live demo" section of your notebook. Please also share a link, so that the whole class can ask their own questions.
2. **Walk us through part of your code** (about 5 minutes, 25 points). I'll choose the part at random, and you'll find out what it is when it's your turn. Everyone will get a different part. You'll put your notebook on the screen, and tell us what the idea is, how *your* code carries it out, what you tested, and how we can see that it works. You can run your code and draw on the whiteboard, but you won't be able to use notes or AI. Have your notebook open and already run before class starts.
3. **Answer questions** from me and your classmates (about 2 minutes, 15 points).

The best way to prepare is to make sure that you understand how *all* of your notebook works. Try explaining each part out loud, without looking at your code!

### Sharing Your Demo

You'll share the same notebook that you turn in, so you don't need to make a separate version. (My grading tools skip the "Live demo" section, so it's fine for the last line to wait for somebody to type.)

1. Open your copy of the notebook in Colab (the one in your Google Drive). Click **Share**, change "Restricted" to "Anyone with the link", and copy the link.
2. Test it the way your classmates will use it. Open the link in a private browser window, and sign in to Colab. Then run only the setup, the knowledge base, both searches, `generate_response()`, `chat()`, and the "Live demo" section. It should be ready to use in less than 2 minutes.
3. Post your link on Discord on the day of the session, before 12:15, and tell everybody which sections to run.

If your notebook is late, or if you can't make it to the session, you'll present to me during an office hour within 1 week of the X-hour. The [syllabus](https://context-lab.com/llm-course/syllabus/) has the details.

---

## Grading Rubric (100 points)

If you meet all of the requirements, you'll earn a solid "B." To move into (potential) "A" territory, you'll need to go above and beyond, or go especially deep into one or more parts of the assignment. If you're not sure what that might look like, please ask me!

Your notebook is scored out of 100 points, using the categories below. That score counts for 50 of the 100 points for this assignment, and your presentation is worth the other 50. For example, if you earn 90 points for your notebook and 43 for your presentation, your grade would be 0.5 × 90 + 43 = 88. Bonus points only count if you earn at least 20 of the 25 walkthrough points. (The "Interactive Demo" in the table is part of your notebook. It's separate from your live presentation.)

| Component | Points | Criteria |
|-|-|-|
| **Part 1: Semantic Search** | 20 | Implement `semantic_search()` using sentence-transformers |
| **Part 2: TF-IDF Baseline** | 10 | Implement `tfidf_search()` using scikit-learn |
| **Part 3: Response Generation** | 15 | Implement `generate_response()` with confidence logic |
| **Part 4: Evaluation** | 20 | Implement `evaluate_retrieval()` and create a bar chart |
| **Part 5: Error Analysis** | 10 | 8+ examples with explanations, and an analysis paragraph |
| **Part 6: Interactive Demo** | 5 | Implement `chat()`, and save a sample conversation |
| **Part 7: Reflection Essay** | 10 | 300-500 word reflection |
| **Code Quality** | 10 | Clean, well-commented code that runs from top to bottom |

**Bonus opportunities (+1 point each):**
- Multi-turn conversation: implement `ConversationManager` to keep track of context
- LLM-based generation: use FLAN-T5 to generate responses
- Hybrid search: combine the TF-IDF and semantic scores
- UMAP visualization: visualize the FAQ embedding space

To earn the point, the bonus has to work, and you need to explain it (what you did, and what you found). Bonus points are capped at +5 on every problem set, but since there are only four options here, the most you can earn on this one is +4.

---

## Tips for Success

### Start Small

Try each function on something tiny, where you can work out the answer by hand. (For example, what should the MRR be if the first relevant entry is always in second place?) Then run it on the full FAQ and all of the test queries.

### Recommended Timeline

| Day | Tasks |
|-|-|
| 1-2 | Read through the notebook, and build both searches (Parts 1 and 2) |
| 3 | Write `generate_response()` and `chat()`, and save a sample conversation (Parts 3 and 6) |
| 4 | Evaluate both search methods, and make your bar chart (Part 4) |
| 5 | Choose and explain your examples, and write your analysis paragraph (Part 5) |
| 6 | Write your reflection (Part 7), and try a bonus if you'd like to |
| 7 | Clean up, check the "Live demo" section and that everything runs, submit |

---

## Using AI

You're encouraged to use Claude, ChatGPT, Gemini, or any other AI tool (including models that run on your own computer) ([here's how to set one up](https://context-lab.com/llm-course/coding-agents/)) to:
- Debug errors and understand library APIs
- Generate boilerplate code
- Explain concepts (e.g., cosine similarity, TF-IDF, or MRR)

You must:
- Understand all of the code you submit
- Write your own explanations, analyses, and reflections, in your own words and without using AI
- Tell me what AI did, in your [AI disclaimer](#ai-disclaimer-statement)

The [syllabus](https://context-lab.com/llm-course/syllabus/) has the full AI policy, including what happens if somebody doesn't follow it.

---

## Questions?

This page and the notebook should cover most of what you need, and the Lecture 17 slides go through RAG in more detail. If you're still stuck, please ask on our course Discord, come to office hours, or send me an email!
