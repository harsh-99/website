// Everything personal on the site lives here, so you can edit it in one place.

export const site = {
  name: 'Harsh Maheshwari',
  role: 'Senior Applied Scientist at Amazon',
  tagline: 'I make large models small and fast enough to run at the edge.',
  // The homepage title and the text under it in Google results.
  seoTitle: 'Harsh Maheshwari · Applied Scientist at Amazon · IIT Kharagpur',
  description:
    'Harsh Maheshwari is a Senior Applied Scientist at Amazon and an IIT Kharagpur (IIT KGP) alum, working on efficient ML, model compression, vision and retrieval.',
  location: 'Seattle',
  employer: { name: 'Amazon', url: 'https://www.amazon.com' },
  school: {
    name: 'Indian Institute of Technology Kharagpur',
    alternateName: ['IIT Kharagpur', 'IIT KGP'],
    url: 'https://www.iitkgp.ac.in',
  },

  photo: '/harsh.jpg',
  photoAlt: 'Harsh smiling in front of the Golden Gate Bridge',

  // Leave a link as '' to hide it.
  links: {
    email: 'harshmaheshwari135@gmail.com',
    x: 'https://x.com/HarshMheshwari',
    linkedin: 'https://www.linkedin.com/in/harsh-99',
    github: 'https://github.com/harsh-99',
    scholar: 'https://scholar.google.com/citations?user=YrPo7NEAAAAJ&hl=en',
  },
};

export const about = [
  "I'm Harsh Maheshwari, a Senior Applied Scientist at Amazon, where I've worked since 2021. These days I'm on the edge AI team, working on model compression: making large models small and fast enough to run on-device without losing what makes them good.",
  'Before that I led the science for an internal multi-agent analytics assistant, helped grow a GenAI assistant for Amazon sellers into an agentic platform, and shipped vision and language models for ads and retail. My roots are in computer vision, from domain-adaptive detection at CMU to video inpainting and medical imaging at IIT Kharagpur (IIT KGP), where I graduated in 2021 as the Gold Medalist for Best All-Rounder of my batch.',
  'I write here about experiments, papers I like and things I learn along the way.',
];

export const focus = [
  { k: 'Efficient ML', v: 'Quantization, pruning and distillation for on-device models' },
  { k: 'LLM agents', v: 'Orchestration, evaluation and LLM-as-judge for assistants that reason over data' },
  { k: 'Retrieval and RAG', v: 'Dense retrievers, instructions, and getting citations right' },
  { k: 'Computer vision', v: 'Detection, segmentation, video and domain adaptation' },
];

export const experience = [
  { when: '2026', what: 'Senior Applied Scientist, Edge AI', where: 'Amazon', note: 'Model compression so large models can run on-device.' },
  { when: '2026', what: 'Science lead, analytics assistant', where: 'Amazon', note: 'Re-architected a multi-agent analytics assistant around a ReAct orchestrator, with per-capability evals and an LLM-as-judge.' },
  { when: '2024', what: 'Applied Scientist II, Selling Assistant', where: 'Amazon', note: 'Grew a seller-facing GenAI assistant from one RAG component into an agentic platform across four marketplaces. Built CiteFix.' },
  { when: '2021', what: 'Applied Scientist, Ads and Retail ML', where: 'Amazon', note: 'Address validation, automatic text correction in video ads, and a 7B model distilled from a 70B teacher for ad moderation.' },
  { when: '2021', what: 'ML intern', where: 'Gan Studio', note: 'Neural vocoders and multi-speaker text-to-speech.' },
  { when: '2020', what: 'Applied Scientist intern', where: 'Amazon India', note: 'Learning from weak labels for new ad policies.' },
  { when: '2019', what: 'Research intern', where: 'CyLab, Carnegie Mellon University', note: 'Domain-adaptive object detection with Prof. Marios Savvides.' },
  { when: '2016', what: 'Integrated M.Tech, Electrical Engineering, minor in CS', where: 'IIT Kharagpur', note: 'Theses on video inpainting and adapting 2D CNNs to 3D medical volumes. Self-driving car team, 2nd of 43 at IGVC.' },
];

export const papers = [
  {
    title: 'CiteFix: Enhancing RAG accuracy through post-processing citation correction',
    authors: '**H Maheshwari**, S Tenneti, A Nakkiran',
    venue: 'ACL 2025, Industry Track',
    year: '2025',
    link: '',
  },
  {
    title: 'Distill DSM: Computationally efficient method for segmentation of medical imaging volumes',
    authors: '**H Maheshwari**, V Goel, R Sethuraman, D Sheet',
    venue: 'Medical Imaging with Deep Learning (MIDL)',
    year: '2021',
    link: '',
  },
  {
    title: 'CDTD: A large-scale cross-domain benchmark for instance-level image-to-image translation and domain adaptive object detection',
    authors: 'Z Shen, M Huang, J Shi, Z Liu, **H Maheshwari**, Y Zheng, X Xue, et al.',
    venue: 'International Journal of Computer Vision',
    year: '2021',
    link: '',
  },
  {
    title: 'MSN: Efficient online mask selection network for video instance segmentation',
    authors: 'V Goel, J Li, S Garg, **H Maheshwari**, H Shi',
    venue: 'arXiv preprint · 3rd place, YouTube-VIS challenge at CVPR 2021',
    year: '2021',
    link: '',
  },
  {
    title: 'SCL: Towards accurate domain adaptive object detection via gradient detach based stacked complementary losses',
    authors: 'Z Shen, **H Maheshwari**, W Yao, M Savvides',
    venue: 'arXiv preprint',
    year: '2019',
    link: '',
  },
  {
    title: 'Traffic sign classification using hybrid HOG-SURF features and convolutional neural networks',
    authors: 'R Madan, D Agrawal, S Kowshik, **H Maheshwari**, S Agarwal, et al.',
    venue: 'ICPRAM',
    year: '2019',
    link: '',
  },
  {
    title: 'Design and implementation of autonomous ground vehicle for constrained environments',
    authors: 'GRK Kiran, IK Deo, S Agrawal, S Haldar, H Shah, S Rudra, **H Maheshwari**, et al.',
    venue: 'IEEE International Conference on Robotic Computing (IRC)',
    year: '2019',
    link: '',
  },
];
