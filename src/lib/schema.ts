// Structured data (schema.org JSON-LD) that tells Google who you are and who wrote each post.
// Everything comes from src/site.config.ts, so edit your details there, not here.
import { site, focus } from '../site.config';
import type { Post } from './posts';

const personId = (home: URL) => `${home}#person`;

// Turns an object into JSON that is safe to put inside a <script> tag.
export const jsonLd = (data: object) => JSON.stringify(data).replace(/</g, '\\u003c');

export function personGraph(siteUrl: URL) {
  const home = new URL('/', siteUrl);
  const L = site.links;
  return {
    '@context': 'https://schema.org',
    '@graph': [
      {
        '@type': 'Person',
        '@id': personId(home),
        name: site.name,
        url: home.href,
        image: new URL(site.photo, home).href,
        description: site.description,
        jobTitle: site.role.split(' at ')[0],
        worksFor: { '@type': 'Organization', name: site.employer.name, url: site.employer.url },
        alumniOf: {
          '@type': 'CollegeOrUniversity',
          name: site.school.name,
          alternateName: site.school.alternateName,
          url: site.school.url,
        },
        homeLocation: { '@type': 'Place', name: site.location },
        knowsAbout: focus.map((f) => f.k),
        sameAs: [L.linkedin, L.x, L.scholar, L.github].filter(Boolean),
      },
      {
        '@type': 'WebSite',
        '@id': `${home}#website`,
        url: home.href,
        name: site.name,
        author: { '@id': personId(home) },
      },
      {
        '@type': 'ProfilePage',
        '@id': `${home}#profile`,
        url: home.href,
        name: site.seoTitle,
        isPartOf: { '@id': `${home}#website` },
        mainEntity: { '@id': personId(home) },
      },
    ],
  };
}

export function postSchema(post: Post, siteUrl: URL) {
  const home = new URL('/', siteUrl);
  const url = new URL(`/blog/${post.id}/`, home).href;
  const { title, description, date, updated, tags } = post.data;
  const author = { '@type': 'Person', '@id': personId(home), name: site.name, url: home.href };
  return {
    '@context': 'https://schema.org',
    '@type': 'BlogPosting',
    headline: title,
    description,
    url,
    mainEntityOfPage: url,
    datePublished: date.toISOString(),
    dateModified: (updated ?? date).toISOString(),
    author,
    publisher: author,
    image: new URL('/og.jpg', home).href,
    keywords: tags.join(', '),
  };
}
