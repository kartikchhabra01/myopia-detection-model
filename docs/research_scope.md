# Research scope

The current task establishes repository structure and audits files. It does not train a model.

Image data may support image-level classification or feature extraction only after the modality, label provenance, and patient-level grouping are validated. A folder name or filename is not verified ground truth.

Longitudinal progression prediction is a different task. It requires linked patient records, examination dates, and repeated outcome measurements such as spherical equivalent (SE) or axial length (AL), with defined prediction horizon and clinically sound validation. An image-only dataset without these records cannot establish progression or treatment effect. Intervention analysis additionally requires reliable treatment assignment and outcome data.

The audit summarizes metadata schema without emitting patient-level values. Any use of clinical data must follow applicable consent, ethics, privacy, and institutional requirements.
