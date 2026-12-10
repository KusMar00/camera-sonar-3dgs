# ITU thesis structure guideline (binding for all thesis writing)

Pasted by the user on 2026-12-09 and again on 2026-12-10. Every draft, section placement and review of the thesis
follows this. Verbatim:

> Your report should be structured similarly as suggested in the following:
> 1. Introduction: What is the problem and why is it important? What is your goal and research question?
> 2. Related Work: What has been done in this area before? Is there a consensus? Which problems persist, which gaps
>    did you identify if any?
> 3. Methods: How was the research conducted? Describe mathematical methods, and your adaptations if any. (Note that
>    implementation details should go in the experiments section.)
> 4. Experiments: What did you do? Describe the experiments conducted to evaluate your methods or algorithms. How do
>    you measure your success, i.e. what are quantitative and qualitative measures? What would be needed to reproduce
>    your study? (Refer to methods section when needed.)
>    - Data: Which data did you use? How did you collect it? (Might be a separate chapter.)
>    - Implementation Details: specific parameter settings.
> 5. Results: What did you find? How did it turn out? Present your outcomes objectively in graphs and tables, highlight
>    most important findings. Save the interpretation for later.
> 6. Discussion: What do the results mean and how do they compare to related work? Did the experiments work out as
>    intended? Can you answer your research question(s)? How do they relate to your hypothesis? Did you find something
>    unexpected? In case you have further ideas for future work, and how to address shortcomings you found. (might
>    also go in Conclusion)
> 7. Conclusion and Future Work: What are the key takeaways and what's next? Summarize and reflect on your findings.
> 8. References: list of references which you used.
> 9. Appendix: not always needed, but might be useful for additional images, large tables etc.
>
> Note: There are variations, e.g. often there are no separate sections for experiments and results.

## Placement rules derived from it

| Kind of content | Goes in |
|---|---|
| Problem, motivation, goal, RQs | Introduction |
| Prior methods and datasets, consensus, open problems, **the gap** | Related Work (must end by naming the gap) |
| Equations, models, our adaptations and *why* | Methods (no numbers of settings, no repos/commits) |
| Which data, how recorded, preprocessing, poses, GT, synthetic turbidity | Data chapter |
| Experiment design, metrics, what is needed to reproduce | Experiments |
| Parameter values, schedules, code base, repos/commits, hardware, run time | Experiments / Implementation details |
| Numbers and figures of outcomes, stated without interpretation | Results |
| Meaning, comparison with related work, RQ answers, hypotheses, surprises | Discussion |
| Takeaways, limitations, future work | Conclusion (future work may also go in Discussion) |
| Large tables, extra renders | Appendix |

Test for any paragraph: does it say *what the method is* (Methods), *what data went in* (Data), *how it was run and
measured* (Experiments), *what came out* (Results) or *what that means* (Discussion)? A paragraph that does two of
these is split.

# Writing rules (agreed with the user 2026-12-10)

## How we work
1. Overleaf is the master. Claude may edit the .tex files in `drafts/`, and lists every change: file, section, exact
   old text -> new text (new blocks: where they go). The user copies each change to Overleaf.
2. Re-read a file before editing it; the user may have pasted a newer version.
3. The user's own prose is changed only when asked. Otherwise Claude lists suggestions and the user decides.

## Language
4. British spelling (optimise, initialise, colour, behaviour).
5. "We" for our own work. Present tense for methods and data ("the sonar measures"), past tense for experiments that
   were run ("we trained").
6. Plain statements. No rhetorical lead-ins ("X is equally relevant", "Crucially,", "Notably,", "It is worth noting").
7. Spell out each abbreviation at its first use in each chapter: "forward-looking sonar (FLS)".
8. Match the user's own level of English. The user writes clear, direct sentences of short to medium length with
   everyday academic words ("Additionally", "Moreover", "this means"). Drafts must read like the user wrote them on a
   careful day: common words over rare ones (use, not utilise; show, not demonstrate; because, not owing to), one idea
   per sentence, no stacked subordinate clauses, no showy turns of phrase ("each step fixes what the previous could
   not", "carries over to every result", "bounds how precisely"). If a sentence would sound odd read aloud by the
   user, rewrite it simpler.
9. No AI-style language or symbols: no arrows (-> or \rightarrow in prose and tables), no em dashes, no
   "not X, but Y" contrasts used for effect, no triads of adjectives, no colon-reveal sentences ("The reason is
   simple: ..."), no summary sentence at the end of a paragraph that repeats the paragraph. Bold run-in labels only
   where a list really needs them.

## Length
10. Reduce bloat as much as possible. Every sentence must add a fact, a reason or a needed link. Cut: "This section
    describes...", restating what was just said, hedges on hedges, examples where the statement is already clear, and
    detail the reader does not need to understand or reproduce the work (it goes to an appendix or is dropped).
    When drafting, write it, then cut it by about a quarter.

## Numbers and claims
11. Every number from data or code gets a LaTeX comment with its source (`% src: prepared/uxo/.../transforms.json`).
12. Claims not verified in data or code (papers, sensor specs, memory) get a \todo{} that says where to confirm.
    Never invent a citation key; check keys against `references.bib`.
13. Thin space before units (`2.5\,cm`); en dash for ranges (`0.70--2.01\,m`).

## LaTeX structure
14. Chapters, sections and subsections are always numbered (\section, \subsection, never the starred forms).
    Paragraphs are never numbered: always \paragraph*{...}. (A \label after \subsection* would take the parent's number.)
15. Placement follows the guideline above; a paragraph that both describes and interprets is split.
16. Always \ref, never \eqref, written with a non-breaking space and no space before it: "Equation~\ref{eq:x}",
    "Section~\ref{sec:x}", "Chapter~\ref{ch:x}" (capitalised when followed by a number).
