export default function SectionHeading({ eyebrow, title, description, action }) {
  return <div className="section-heading">
    <div>
      {eyebrow && <div className="eyebrow">{eyebrow}</div>}
      <h1>{title}</h1>
      {description && <p className="section-description">{description}</p>}
    </div>
    {action && <div className="section-heading-action">{action}</div>}
  </div>;
}
