# A tiny LLM in C++, explained step by step

This program runs a real language model, SmolLM2-135M, in under 400 lines of C++. You type the start of a text, and it writes the rest.

This guide explains all of it, line by line where it matters. You need to know basic C++ (functions, loops, `vector`), but nothing about AI. Keep the code open beside it.

**Contents**

1. [Run it](#1-run-it)
2. [What an LLM really does](#2-what-an-llm-really-does)
3. [A few C++ things to know](#3-a-few-c-things-to-know)
4. [main.cpp: the whole program](#4-maincpp-the-whole-program)
5. [maps.cpp: text to numbers](#5-mapscpp-text-to-numbers)
6. [matrix.cpp: the two basic tools](#6-matrixcpp-the-two-basic-tools)
7. [layer.cpp: one round of thinking](#7-layercpp-one-round-of-thinking)
8. [attention.cpp: looking back](#8-attentioncpp-looking-back)
9. [operations.cpp: the maths inside](#9-operationscpp-the-maths-inside)
10. [sampling.cpp: choosing a word](#10-samplingcpp-choosing-a-word)
11. [loader.cpp: reading the model file](#11-loadercpp-reading-the-model-file)
12. [One token's journey](#12-one-tokens-journey)
13. [The numbers in the code](#13-the-numbers-in-the-code)
14. [Good to know](#14-good-to-know)


---

## 1. Run it

From `D:\LearnLLM` (not from inside `simple`):

```
g++ -std=c++23 -O3 -ffast-math -march=native -fopenmp simple/*.cpp -o simple/main.exe
.\simple\main.exe
```

Type something like `Once upon a time` and press Enter. Press `Ctrl+C` to stop early.

| Flag | Why it's there |
|---|---|
| `-std=c++23` | use modern C++ |
| `-O3` | make the program fast |
| `-ffast-math` | let the compiler reorder additions, so it can do several at once |
| `-march=native` | use all the features of your CPU |
| `-fopenmp` | turn on the `#pragma omp` line that uses all CPU cores |

---

## 2. What an LLM really does

A language model does one thing: **it guesses the next piece of text.**

Give it "The capital of France is", and it gives a score to every piece of text it knows. These are its real top choices:

| Next piece | Probability |
|---|---|
| ` the` | 26.2% |
| ` Paris` | 9.4% |
| ` located` | 7.3% |
| ` called` | 4.4% |
| ` a` | 3.9% |

To write a whole story, the program picks one, adds it to the text, and asks again.

```
"Once upon a time"           -> guess " there"
"Once upon a time there"     -> guess " was"
"Once upon a time there was" -> guess " a"
...
```

There is no plan and no database of facts. All the knowledge is in 134.5 million numbers, called **weights**, which were set during training. This program doesn't train anything. It only uses the finished weights.

### The whole path

```
"Once upon a time"
      |
      |  encode                text -> token IDs
      v
   run_token                   each token goes through 30 layers
      |
      |  matvec                compare the result with every token
      v
   49152 scores
      |
      |  sample                pick one token
      v
   decode and print
      |
      +---> back to run_token with the new token
```

A **token** is a piece of text: a word, part of a word, or a punctuation mark.

---

## 3. A few C++ things to know

**`floats`** is a short name made in `llm.h`:

```cpp
using floats = vector<float>;
```

**`const floats& x`** means "use the caller's list, but don't change it". Without the `&`, C++ would copy the whole list each time.

**`floats& x`** (no `const`) means the function may change the caller's list. `rope` and `softmax` do this.

**`for (float number : x)`** goes through every number in `x`.

**`.push_back(...)`** adds something to the end of a list.

**`struct`** groups variables together. There are two:

```cpp
struct Layer {
    floats input_norm, q, k, v, o;
    floats post_norm, gate, up, down;
    vector<floats> keys[3], values[3];
};

struct Model {
    floats embedding, final_norm;
    vector<Layer> layers;
};
```

A `Layer` has 9 lists of weights, which never change. It also has `keys` and `values`, its memory of earlier tokens, which grows as the text gets longer. A `Model` has 30 layers and two more lists of weights.

**`llm.h`** lists every shared function, so each `.cpp` file can call functions from the others.

---

## 4. main.cpp: the whole program

### Settings

```cpp
float temperature = 0.8;
int top_k = 40;
int max_tokens = 500;
```

`temperature` and `top_k` are explained in [section 10](#10-samplingcpp-choosing-a-word). `max_tokens` is the most tokens to write.

### Loading

`main` loads three files:

| File | Contents |
|---|---|
| `model.safetensors` | the weights |
| `vocab.json` | every token and its ID |
| `merges.txt` | the rules for splitting words |

`vocab` goes from ID to text. The program also needs text to ID, so it builds the reverse:

```cpp
token_ids[vocab[id]] = id;
```

### Reading the prompt

```cpp
for (int id : encode(text, token_ids, merges)) {
    x = run_token(model, id, pos);
    pos++;
}
```

Each token of your prompt goes through the model, one at a time. `pos` is its position: 0, 1, 2 and so on.

Each time, `x` is overwritten. Only the last one is used, because it comes from the last token and has seen all the others. The earlier tokens weren't wasted: they left their keys and values in the layers' memory.

### Writing

```cpp
floats scores = matvec(model.embedding, rmsnorm(x, model.final_norm));
int next = sample(scores, temperature, top_k, rng);
if (next == 0) break;

cout << decode(vocab[next]) << flush;
x = run_token(model, next, pos);
pos++;
```

1. **Score** all 49152 tokens.
2. **Pick** one.
3. **Stop** if it's token 0, which means "end of text".
4. **Print** it. `flush` shows it right away, so you see the text appear bit by bit.
5. **Run** it through the model, so the next guess knows about it.

This loop is how every LLM writes, including the big ones.

### Where do the scores come from?

`model.embedding` is a table with 49152 rows, one for each token, and 576 columns. `x` is also 576 numbers. `matvec` compares `x` with every row, and a row that points the same way as `x` gets a high score.

So the 30 layers have one job: turn the last token's numbers into something that looks like the *next* token's numbers.

---

## 5. maps.cpp: text to numbers

The model can't read letters. `encode` turns text into IDs in three steps:

```
"It's 42, ok"

1. split_words:   It    's    (space)   4    2    ,    (space)ok
2. bpe:           It    's    Ġ         4    2    ,    Ġok
3. look up IDs:   1589  506   216       36   34   28   10907
```

### Step 1: `split_words`

One rule, called a **regular expression**, describes what a word looks like. Its parts are separated by `|`, and the first part that fits is used:

| Part of the rule | Matches |
|---|---|
| `'s\|'t\|'re\|'ve\|'m\|'ll\|'d` | endings such as the `'s` in `It's` |
| `[0-9]` | one digit |
| ` ?[a-zA-Z]+` | letters, with a space in front if there is one |
| ` ?[^ a-zA-Z0-9]+` | punctuation, with a space in front if there is one |
| ` +(?![^ 0-9])` | extra spaces, or spaces before a digit |
| ` +` | any other spaces |

How to read the symbols:

- `[a-z]` means any one of these characters, and `[^a-z]` means anything except these
- `+` means one or more
- `?` means it may or may not be there
- `(?!...)` means "but only if this does *not* come next"

A space joins the word **after** it. So `The capital of` becomes `The`, ` capital`, ` of`. The model was trained this way, so the program must do the same.

### Step 2: `bpe`

The model doesn't know every word, but it knows 49152 pieces, and any word can be built from them. **BPE** (byte pair encoding) finds the right pieces.

It starts with single characters. A space is written as `Ġ`, because that's how the model's files write it:

```cpp
pieces.push_back(c == ' ' ? "Ġ" : string(1, c));
```

Then it repeats: look at every pair of neighbours, find the pair with the smallest number in `merges`, and join it. Here is ` the`, with the real numbers:

| Pieces | Pairs and their numbers | Join |
|---|---|---|
| `Ġ` `t` `h` `e` | `Ġ t` = **1**, `t h` = 122, `h e` = 4 | `Ġt` |
| `Ġt` `h` `e` | `Ġt h` = 44, `h e` = **4** | `he` |
| `Ġt` `he` | `Ġt he` = **9** | `Ġthe` |
| `Ġthe` | no pairs left | done |

A small number means the pair was found early in training the tokenizer, because it's very common.

In the code, `best` is the position of the best pair. If it's still `-1` after checking them all, no rule fits, and the word is finished:

```cpp
if (best == -1) return pieces;

pieces[best] += pieces[best + 1];
pieces.erase(pieces.begin() + best + 1);
```

A common word ends up as one piece. A rarer one stays in several: ` unbelievably` becomes `Ġunbelie`, `v`, `ably`.

### Step 3: look up the IDs

`token_ids[piece]` gives the ID of each piece.

### Going back: `decode`

`decode` replaces `Ġ` with a space and `Ċ` with a new line. The `2` in `text.replace(pos, 2, " ")` is there because each of these characters takes 2 bytes.

---

## 6. matrix.cpp: the two basic tools

### `matvec`: matrix × list

This is the most important operation in the program. Nearly all of the time is spent here.

A **matrix** is a table of numbers. To multiply it by a list, take each row, multiply it by the list number by number, and add up the results:

```
[1 2 3]   [1]     1*1 + 2*1 + 3*1     [ 6]
[4 5 6] × [1]  =  4*1 + 5*1 + 6*1  =  [15]
          [1]
```

So 3 numbers went in and 2 came out. **A matrix can change how many numbers there are.** Every step in the model that "makes" something from `x` is a `matvec` with a different matrix.

The table is stored as one long list, row after row:

```
matrix = {1, 2, 3, 4, 5, 6}
          -- row 0  -- row 1

row r, column c  ->  matrix[r * cols + c]
```

The function works out the size itself. The list's length gives the columns, and the rest gives the rows:

```cpp
int cols = x.size();
int rows = matrix.size() / cols;
```

`#pragma omp parallel for` shares the rows between the CPU's cores. This is safe because each core writes to different results.

**A way to think about it:** multiplying two lists and adding up is called a **dot product**. It's large when the two lists are similar. So each row of the matrix asks a question about `x`, and the result says how strongly the answer is "yes".

### `rmsnorm`: keep the numbers a sensible size

After many layers, numbers could become huge or tiny. This function brings them back to a normal size:

1. square every number and add them up
2. divide by how many there are, which gives the average square
3. take the square root: this is the "typical size" of the numbers
4. divide every number by it, then multiply by a learned weight

```
{3, 4}    typical size 3.54   ->  {0.85, 1.13}
{30, 40}  typical size 35.4   ->  {0.85, 1.13}
```

Both give the same answer. The size is gone, but the pattern is still there. The small `0.00001f` prevents dividing by zero.

---

## 7. layer.cpp: one round of thinking

The model has 30 layers, and each is one round of thinking. They all run the same code with different weights.

### `run_layer`

```cpp
floats h = add(x, attention(rmsnorm(x, layer.input_norm), pos, layer));
return add(h, feed_forward(rmsnorm(h, layer.post_norm), layer));
```

Read it from the inside out:

```
x --> rmsnorm --> attention -----> add --> h --> rmsnorm --> feed_forward --> add --> result
 \                                /        \                                 /
  \------------------------------/          \-------------------------------/
```

- **Attention** lets the token collect information from earlier tokens.
- **Feed-forward** lets the token think about what it has collected, on its own.

**Why add?** Each part gives a small correction, not a replacement. The original `x` always gets through, so information from early layers isn't lost. This is called a **residual connection**.

### `run_token`

```cpp
auto row = model.embedding.begin() + id * 576;
floats x(row, row + 576);
```

This copies the token's row from the embedding table. These 576 numbers are the token's starting meaning, learned in training. Tokens with similar meanings tend to have similar numbers.

Then `x` goes through the 30 layers. At first it only stands for one word. By the end, it holds what the model has worked out from the whole text so far.

---

## 8. attention.cpp: looking back

In "The capital of France is", the word "is" says nothing about what comes next. The model has to look back at "capital" and "France". **Attention** does this.

### Query, key and value

Each token makes three things from its numbers:

| Code | Name | Meaning |
|---|---|---|
| `q` | query | what am I looking for? |
| `k` | key | what do I have? |
| `v` | value | what will I give you? |

It's like a library. The query is what you ask for, the keys are the labels on the books, and the values are what's inside them. You compare your question with every label, and read most from the books that fit best.

```cpp
floats q = matvec(layer.q, x);      // 576 numbers
floats k = matvec(layer.k, x);      // 192 numbers
floats v = matvec(layer.v, x);      // 192 numbers
```

### Heads

One search isn't enough. One **head** might look for the subject of the sentence, while another looks at the word just before. So the numbers are cut into heads of 64:

- `q` has 576 numbers: **9 heads**
- `k` and `v` have 192 numbers: **3 heads**

`get_head(q, h)` copies out the 64 numbers of head `h`.

Three query heads share each key/value head, which saves memory and work:

```
query heads        0  1  2    3  4  5    6  7  8
                    \ | /      \ | /      \ | /
key/value heads       0          1          2
```

In C++, dividing two `int`s throws away the remainder. So `h / 3` gives 0, 0, 0, 1, 1, 1, 2, 2, 2, which is exactly the right head.

### First loop: remember this token

```cpp
floats key = get_head(k, h);
rope(key, pos);
layer.keys[h].push_back(key);
layer.values[h].push_back(get_head(v, h));
```

The new key and value go into the layer's memory. This memory is the **KV cache**.

Without it, writing the 100th token would mean running the 99 earlier ones again. With it, each token goes through the model only once.

### Second loop: search

```cpp
floats query = get_head(q, h);
rope(query, pos);
floats result = attend(query, layer.keys[h / 3], layer.values[h / 3]);
```

Each of the 9 heads searches the memory and gets 64 numbers back. They're joined into one list of 9 × 64 = 576 numbers.

The last `matvec`, with `layer.o`, mixes what the 9 heads found.

### Why can't it look ahead?

When a token runs, the memory only holds that token and the ones before it. Later tokens don't exist yet.

---

## 9. operations.cpp: the maths inside

### `rope`: where is each word?

"Dog bites man" and "man bites dog" have the same words. Attention alone can't tell them apart, because it only compares contents. **RoPE** adds the position by *rotating* the numbers.

The 64 numbers make 32 pairs: number `i` and number `i + 32`. Think of each pair as an arrow on paper. The function turns that arrow by an angle:

```cpp
float angle = pos / pow(100000.0f, i / 32.0f);
```

- A later position means a bigger angle.
- The first pair (`i = 0`) turns fast: the angle is just `pos`. The last pair turns very slowly. It's like the hands of a clock, where the fast and slow hands together tell the exact time.

These two lines are the standard formula for rotating an arrow `(a, b)`:

```cpp
head[i] = a * cos(angle) - b * sin(angle);
head[i + 32] = a * sin(angle) + b * cos(angle);
```

`a` and `b` are saved first, because the second line still needs the old `head[i]`.

**Why it works:** when a query and a key are compared, what counts is the angle *between* them. That depends only on how far apart the two tokens are.

Only queries and keys are rotated. Values aren't, because they're never compared.

### `softmax`: scores to probabilities

Scores can be any numbers. Softmax makes them positive, and makes them add up to 1:

```
scores         1      2      3
exp(score)     2.72   7.39   20.09     total 30.19
divided        0.09   0.24   0.67      total 1
```

`exp` makes every number positive and stretches the differences, so the best score gets the biggest share.

The code subtracts the biggest score first. This doesn't change the result, but it prevents a problem: `exp(1000)` is too large for a `float`, while `exp(0)` is just 1.

### `attend`: one head's search

**Step 1: compare the query with every key.** This is a dot product: a large result means a good match.

```cpp
scores.push_back(sum / 8);
```

Dividing by 8 (the square root of 64) keeps the scores from getting so large that one token takes everything.

**Step 2: `softmax`** turns the scores into shares.

**Step 3: mix the values**, using those shares.

A small example with two earlier tokens:

```
             score    share    value
token 0      1.0      0.73     10
token 1      0.0      0.27     20

result = 0.73 * 10 + 0.27 * 20 = 12.7
```

The result is mostly token 0's value, with some of token 1's. In the real program, each value is a list of 64 numbers, but the idea is the same.

### `feed_forward`: thinking about it

```cpp
floats gate = matvec(layer.gate, x);     // 576 -> 1536
floats up = matvec(layer.up, x);         // 576 -> 1536
up[i] *= gate[i] / (1 + exp(-gate[i]));  // let some through
return matvec(layer.down, up);           // 1536 -> 576
```

It spreads the information over more numbers, decides which of them matter, and brings it back to 576.

The formula in the middle is called **SiLU**. It works like a soft switch:

| `gate` | result | meaning |
|---|---|---|
| -10 | about 0 | closed |
| -1 | -0.27 | almost closed |
| 0 | 0 | closed |
| 1 | 0.73 | partly open |
| 10 | about 10 | open |

**Why it matters:** this curve is not a straight line. If the whole model only used `matvec`, 30 layers could be squeezed into one matrix, and the extra layers would be useless.

---

## 10. sampling.cpp: choosing a word

Why not always take the best token? Because small models then get stuck:

```
The capital of France is the capital of the country.
The capital of France is the capital of the country.
The capital of France is the capital of the country.
```

So `sample` picks at random, but good tokens have a better chance.

**Step 1: find the limit.** `partial_sort` puts the 40 best scores first, and the 40th one is the limit:

```cpp
float lowest = best[top_k - 1];
```

**Step 2: remove the rest and use the temperature.**

```cpp
score = score < lowest ? -1000000 : score / temperature;
```

This is a short `if`. Below the limit, the score becomes -1000000, and `softmax` turns that into 0. Otherwise, it's divided by the temperature.

**Step 3: `softmax`** makes probabilities.

**Step 4: pick.** `discrete_distribution` is like a wheel of fortune, where likely tokens have bigger slices.

### What temperature does

Dividing by a number below 1 makes the differences between scores bigger. These are the real chances after "The capital of France is", before the top 40 are cut off:

| Token | temperature 1.0 | temperature 0.8 |
|---|---|---|
| ` the` | 26% | 45% |
| ` Paris` | 9% | 13% |
| ` located` | 7% | 9% |

A lower temperature makes the favourite stronger, so the text is safer but duller. A higher one makes it more surprising, and then more like nonsense.

This also shows why the program sometimes writes "Paris" and sometimes something else.

---

## 11. loader.cpp: reading the model file

You can read this file last. It has nothing to do with AI.

### What's in the file

```
| 8 bytes: size of the header | header: text | all the numbers |
```

The header is a table of contents, with an entry like this for each list of weights:

```
"model.norm.weight":{"dtype":"BF16","shape":[576],"data_offsets":[269028864,269030016]}
```

The two numbers in `data_offsets` say where its data begins and ends.

### `load_tensor`

```cpp
size_t at = header.find("\"" + name + ".weight\"");
at = header.find("[", header.find("data_offsets", at)) + 1;
size_t begin = stoull(header.substr(at, 20));
at = header.find(",", at) + 1;
size_t end = stoull(header.substr(at, 20));
```

It searches the header like you would by eye: find the name, then the next `data_offsets`, then the `[`. `stoull` reads the number there and stops at the first character that isn't a digit.

```cpp
file.seekg(8 + header.size() + begin);
file.read((char*)raw.data(), end - begin);
```

`seekg` jumps to the right place. The offsets count from the end of the header, so its size and the first 8 bytes have to be added.

### 16 bits to 32 bits

To keep the file small, each number is saved in 16 bits. This format, **BF16**, is simply the first half of a normal 32-bit float:

```
float:  0 01111111 0000000 0000000000000000   = 1.0
BF16:   0 01111111 0000000                    = 1.0, less exact
```

So `bits << 16` moves the 16 bits to the front and fills the rest with zeros. `bit_cast<float>` then says: "these bits are a float". It doesn't change them.

### `load_vocab`

It reads the whole file, `{"<|endoftext|>":0,"<|im_start|>":1,...}`, and jumps from quote to quote. Between two quotes is a token, and after them comes its ID.

Some tokens contain a quote themselves, written as `\"`. That's why it skips a `\` and takes the next character as it is.

`pos += 2` steps over the closing quote and the `:`.

### `load_merges`

Each line is one joining rule, such as `Ġ t`. The line's number says how important it is: smaller means join first. The first line of the file is only a version number, which no real pair ever matches.

---

## 12. One token's journey

This follows " is", the last token of "The capital of France is", with the size of the data at each step:

| Step | What happens | Size |
|---|---|---|
| `encode` | ` is` becomes ID 314 | 1 number |
| embedding | copy row 314 | 576 |
| **each of the 30 layers:** | | |
| `rmsnorm` | normal size | 576 |
| `q`, `k`, `v` | make query, key and value | 576, 192, 192 |
| cache | save the key and value; it now holds 5 tokens | 3 heads × 5 × 64 |
| `attend` × 9 | search the 5 tokens | 9 × 64 |
| `o` | mix the 9 heads | 576 |
| `add` | add to `x` | 576 |
| `rmsnorm` | normal size again | 576 |
| `gate`, `up` | expand | 1536 |
| `down` | shrink | 576 |
| `add` | add again | 576 |
| **after the layers:** | | |
| `rmsnorm` | the final norm | 576 |
| `matvec` | compare with every token | 49152 |
| `sample` | pick one | 1 number |
| `decode` | ID 260 becomes ` the` | text |

Then the new token starts the same journey, at position 5.

---

## 13. The numbers in the code

| Number | Meaning |
|---|---|
| 576 | numbers for each token |
| 64 | numbers in one head |
| 32 | half a head, used in `rope` |
| 9 | query heads |
| 3 | key/value heads |
| 30 | layers |
| 49152 | tokens in the vocabulary |
| 100000 | a constant for `rope` |
| 8 in `attend` | the square root of 64 |
| 8 in `loader.cpp` | the bytes that hold the header's size |

Most of them come from the model's `config.json`. A different model would need different numbers.

---

## 14. Good to know

- **Use plain English prompts.** Characters such as `é` or emoji can turn into the wrong tokens, with no warning.
- **Don't end your prompt with a space.** A space belongs to the next word.
- **It continues text and doesn't chat.** Write the start of something, not a question.
- **It makes things up.** It only guesses likely words. It doesn't know what's true.
- **There are almost no error checks.** If you change the code and get nonsense or a crash, compare it with the version in the folder above.

**How is this different from a big chatbot?** The main ideas are the same: tokens, attention, layers, sampling. The big ones have many more weights, and extra training to answer questions and follow instructions.

---
